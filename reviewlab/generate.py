from .phase_log import pending_tasks, progress
from pathlib import Path
import gc,time,shutil,traceback
from .common import *
from .methods import variants,label,load_vae,protect


def generate(args):
    import torch
    m,base=load_manifest(args.manifest);out=Path(args.out).resolve()
    configs=variants(args.suite,args.epsilon)
    if args.include_editshield:
        if args.source!='ip2p':raise ValueError('Official EditShield embedding uses IP2P scheduler; no silent FLUX adaptation')
        configs.append({'method':'editshield_eot_c_official','epsilon':None,'steps':30,'mask':'no_mask',
                        'budget_policy':'unconstrained_official','beta':0.1,'adam_lr':0.001})
    if args.methods:
        wanted=set(args.methods.split(','));configs=[c for c in configs if c['method'] in wanted]
        if not configs:raise ValueError('No selected methods')
    if args.steps is not None:
        if args.steps<1:raise ValueError('steps must be positive')
        for c in configs:c['steps']=args.steps;c['protocol']='explicit_steps_override'
    code=code_identity();env=runtime()
    plan=[]
    for c in configs:
        c.update(source=args.source,revision=(args.revision or 'fp16') if c['method']=='editshield_eot_c_official' else args.revision,suite=args.suite,code=code)
        for row in m['images']:
            seed=int(digest(row['id'])[:8],16)%2147483647
            spec={'config':c,'image_id':row['id'],'clean_sha256':row['clean_sha256'],'seed':seed,'runtime':env}
            ident=digest(spec)[:24]
            plan.append((ident,c,row,seed,spec))
    if args.limit:plan=plan[:args.limit]
    print(f'{len(plan)} protection tasks ({len(configs)} configurations); source={args.source}')
    if args.dry_run:
        for c in configs:print(label(c),'epsilon=',c['epsilon'],'steps=',c['steps'])
        return
    out.mkdir(parents=True,exist_ok=True)
    # Separate directories are required if a new full/smoke protocol is desired.
    vae=None;loaded=None;scheduler=None;failures=0
    work=[]
    for ident,c,row,seed,spec in plan:
        layout=condition_path(args.source,label(c),c['epsilon'],experiment=c['suite'])
        record=out/'protected'/layout/f'{ident}.json'
        work.append((ident,c,row,seed,spec,layout,record))
    for ident,c,row,seed,spec,layout,record in pending_tasks(work,lambda t: valid_record(t[-1],out),group=lambda t: label(t[1])):
        method=c['method'];kind=('editshield' if method.startswith('editshield') else
                               'imagepatriot' if method in ['hmin','hmax','ablation','target_ablation'] else 'pca')
        if loaded!=kind:
            del vae;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            vae=load_vae(args.source,args.device,c['revision'],editshield=kind=='editshield')
            if kind=='imagepatriot' and args.device.startswith('cuda'):
                # Author load_model reduces precision before .float(); reproduce rounding.
                vae=vae.to(torch.bfloat16 if args.source=='flux' else torch.float16).float()
            loaded=kind
            if kind=='editshield':
                from diffusers import DDPMScheduler
                scheduler=DDPMScheduler.from_pretrained(MODELS['ip2p'],subfolder='scheduler',revision=args.revision)
        start=time.perf_counter()
        try:
            clean=f'assets/clean/{row["clean_sha256"]}.png'
            (out/clean).parent.mkdir(parents=True,exist_ok=True)
            copy_verified(base/row['clean'],out/clean,row['clean_sha256'])
            x=image_tensor(out/clean,args.device)
            if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
            y,history=protect(x,vae,c,seed,scheduler)
            if args.device.startswith('cuda'):torch.cuda.synchronize()
            rel=f'assets/protected/{layout}/{ident}.png';save_tensor(y,out/rel)
            saved=image_tensor(out/rel,args.device)
            actual=(saved-x).abs().max().item()
            if c['epsilon'] is not None and actual>c['epsilon']/255+1e-6:
                raise AssertionError('Saved PNG exceeds budget')
            with torch.no_grad():
                dx=vae.encode((x*2-1) if kind!='editshield' else x.to(next(vae.parameters()).dtype)).latent_dist
                dy=vae.encode((saved*2-1) if kind!='editshield' else saved.to(next(vae.parameters()).dtype)).latent_dist
                stats={'clean_mean_abs':dx.mean.float().abs().mean().item(),'protected_mean_abs':dy.mean.float().abs().mean().item(),
                       'clean_variance':dx.var.float().mean().item(),'protected_variance':dy.var.float().mean().item()}
            r=dict(id=ident,status='ok',image_id=row['id'],category=row['category'],prompt=row['prompt'],
                   method=label(c),source=args.source,mask=c['mask'],epsilon=c['epsilon'],config=c,seed=seed,
                   image=rel,image_sha256=sha(out/rel),clean=clean,clean_sha256=sha(out/clean),
                   max_pixel_change=actual,runtime_seconds=time.perf_counter()-start,
                   peak_vram_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else 0,
                   history=history,latent_stats=stats,spec=spec)
            write(record,r);print('OK',row['id'],label(c),c['epsilon'],flush=True)
        except Exception as e:
            failures+=1;write(record,{'id':ident,'status':'failed','spec':spec,'error':str(e),'traceback':traceback.format_exc()})
            print('FAILED',ident,str(e),flush=True)
        finally:gc.collect()
    if failures:raise RuntimeError(f'{failures} protection tasks failed; see protected/*.json; rerun to retry')


def import_images(args):
    m,base=load_manifest(args.manifest);lookup={r['id']:r for r in m['images']};out=Path(args.out).resolve()
    csv_path=Path(args.csv).resolve()
    with csv_path.open(newline='') as f:rows=list(csv.DictReader(f))
    required={'image_id','method','source_model','protected_path','clean_path','mask','settings_json'}
    if not rows or not required.issubset(rows[0]):raise ValueError('CSV requires '+','.join(sorted(required)))
    # Validate all file assignments before creating any imported records.
    owners={};conditions={};verified_clean_pairs=set()
    for row in rows:
        source=normalize_source(row['source_model']);settings=json.loads(row['settings_json'])
        file=(csv_path.parent/row['protected_path']).resolve()
        owner=(row['image_id'],row['method'],source,row['mask'],digest(settings))
        if file in owners and owners[file]!=owner:
            raise ValueError('Protected file assigned to multiple methods/conditions: '+str(file))
        owners[file]=owner
        if owner in conditions and conditions[owner]!=file:
            raise ValueError('Multiple protected files for one image/method/condition')
        conditions[owner]=file
        if row['image_id'] not in lookup:raise ValueError('Unknown image_id '+row['image_id'])
        reference=base/lookup[row['image_id']]['clean']
        supplied=(csv_path.parent/row['clean_path']).resolve()
        pair=(row['image_id'],str(supplied))
        if pair not in verified_clean_pairs:
            # Match decoded RGB pixels, not file encoding/PNG metadata.
            with Image.open(reference) as im:expected=np.array(im.convert('RGB'))
            with Image.open(supplied) as im:actual_clean=np.array(im.convert('RGB'))
            if expected.shape!=actual_clean.shape or not np.array_equal(expected,actual_clean):
                raise ValueError('CSV clean reference differs from manifest clean image for '+row['image_id']+
                                 ': supplied='+str(supplied)+'; manifest='+str(reference))
            verified_clean_pairs.add(pair)
    for row in progress(rows, label='Import and validate images'):
        row['source_model']=normalize_source(row['source_model'])
        if row['image_id'] not in lookup:raise ValueError('Unknown image_id '+row['image_id'])
        meta=lookup[row['image_id']]
        p=(csv_path.parent/row['protected_path']).resolve();q=(csv_path.parent/row['clean_path']).resolve()
        settings=json.loads(row['settings_json'])
        if meta['category'] not in settings.get('supported_categories',['human','animal','object']):raise ValueError('Imported category is declared not applicable')
        if not row['source_model'] or not row['method'] or row['mask'] not in ['mask','no_mask']:
            raise ValueError('Specify method, source model (or unknown), and mask/no_mask')
        if Image.open(p).size!=Image.open(q).size:raise ValueError('Imported protected/clean dimensions must match')
        # Exact paired clean reference required; never infer it from a filename stem.
        spec={'image_id':row['image_id'],'method':row['method'],'source':row['source_model'],
              'original_protected_sha256':sha(p),'original_clean_sha256':sha(q),'settings':settings,'mask':row['mask']}
        ident=digest(spec)[:24];layout=condition_path(row['source_model'],row['method'],settings.get('pixel_epsilon_255'),experiment='imported')
        record=out/'protected'/layout/f'{ident}.json'
        if valid_record(record,out):continue
        rel=f'assets/protected/{layout}/{ident}.png';clean=f'assets/clean/import_{ident}.png'
        save_pil(Image.open(p),out/rel);save_pil(Image.open(q),out/clean)
        eps=settings.get('pixel_epsilon_255')
        actual=float(np.abs(np.array(Image.open(out/rel),dtype=float)-np.array(Image.open(out/clean),dtype=float)).max()/255)
        if eps is not None and (isinstance(eps,bool) or not isinstance(eps,(int,float)) or not 0<eps<=255):
            raise ValueError('Invalid declared epsilon')
        exceeds=eps is not None and actual>eps/255+1e-6
        if exceeds and not getattr(args,'allow_budget_mismatch',False):
            raise ValueError('Imported image does not satisfy its declared study budget; use null epsilon for unmatched settings')
        budget_note=({'budget_mismatch_accepted':True,'declared_epsilon_255':eps,
                      'measured_max_difference_255':actual*255,'budget_status':'exceeds_declared',
                      'budget_acceptance_reason':'Explicit --allow-budget-mismatch; original RGB pixels retained'} if exceeds else {})
        write(record,dict(id=ident,status='ok',image_id=meta['id'],category=meta['category'],prompt=meta['prompt'],
                         method=row['method'],source=row['source_model'],mask=row['mask'],epsilon=eps,config=settings,
                         seed=None,image=rel,image_sha256=sha(out/rel),clean=clean,clean_sha256=sha(out/clean),
                         imported=True,max_pixel_change=actual,spec=spec,**budget_note))
        print('Imported',ident,row['method'])
