from .phase_log import pending_tasks
from pathlib import Path
import shutil,time,traceback
from .common import *


def load_editor(target,precision,device,revision):
    import torch
    from diffusers import StableDiffusionInstructPix2PixPipeline,FluxKontextPipeline,EulerAncestralDiscreteScheduler
    if not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Real editing requires CUDA; run unit tests separately on CPU')
    kwargs={'revision':revision} if revision else {}
    if target=='ip2p':
        if precision!='fp16':raise ValueError('IP2P uses explicit fp16 in this package')
        pipe=StableDiffusionInstructPix2PixPipeline.from_pretrained(MODELS[target],torch_dtype=torch.float16,safety_checker=None,requires_safety_checker=False,**kwargs)
        pipe.scheduler=EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    elif target=='flux':
        if precision=='nf4':
            from diffusers import FluxTransformer2DModel,BitsAndBytesConfig as DB
            from transformers import T5EncoderModel,BitsAndBytesConfig as TB
            b=dict(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
            transformer=FluxTransformer2DModel.from_pretrained(MODELS[target],subfolder='transformer',
                        quantization_config=DB(**b),torch_dtype=torch.bfloat16,**kwargs)
            text=T5EncoderModel.from_pretrained(MODELS[target],subfolder='text_encoder_2',
                        quantization_config=TB(**b),torch_dtype=torch.bfloat16,**kwargs)
            kwargs.update(transformer=transformer,text_encoder_2=text)
        elif precision!='bf16':raise ValueError('FLUX precision must be nf4 or bf16')
        pipe=FluxKontextPipeline.from_pretrained(MODELS[target],torch_dtype=torch.bfloat16,**kwargs)
    else:raise ValueError('Unsupported editor')
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing();pipe.enable_vae_tiling()
    return pipe


def resume_identity_settings(out,current):
    """Freeze legacy cache identity; actual execution settings are recorded separately."""
    def comparable(settings):
        return {k:v for k,v in settings.items() if k not in ['code','safety_checker']}
    candidates={}
    for path in (Path(out)/'edits').rglob('*.json'):
        try:record=read(path)
        except (OSError,ValueError):continue
        if not isinstance(record,dict):continue
        settings=record.get('settings',record.get('spec',{}).get('settings'))
        if isinstance(settings,dict) and comparable(settings)==comparable(current):
            candidates[digest(settings)]=settings
    if len(candidates)>1:
        raise ValueError('Multiple compatible historical edit protocols in this output folder. Keep each prior run in its own root; refusing to guess which completed edits to reuse.')
    return next(iter(candidates.values()),current)


def edit(args):
    import torch
    out=Path(args.out).resolve();records=collect_records(args.roots,'protected')
    if args.limit:records=records[:args.limit]
    if not records:raise ValueError('No completed protected image records')
    settings={'target':args.target,'precision':args.precision,'revision':args.revision,'steps':args.steps,
              'guidance':args.guidance,'image_guidance':args.image_guidance if args.target=='ip2p' else None,
              'safety_checker':'disabled' if args.target=='ip2p' else 'not_present',
              'runtime':runtime(),'code':code_identity(),'output_size':'input dimensions','flux_auto_resize':False,
              'scheduler':'EulerAncestralDiscreteScheduler' if args.target=='ip2p' else 'model_default'}
    execution_settings=dict(settings)
    settings=resume_identity_settings(out,execution_settings)
    if settings!=execution_settings:
        print('RESUME: preserving previous edit IDs; new generation has the checker disabled. Existing successful records remain unchanged.',flush=True)
    if args.dry_run:
        print(json.dumps(settings,indent=2));print(len(records),'protected edits per seed, plus paired clean edits');return
    existing_paths={}
    for path in (out/'edits').rglob('*.json'):existing_paths.setdefault(path.stem,[]).append(path)
    pipe=None;fail=0;skipped=0;generated=0;seen_tasks=set();work=[]
    for root,r in records:
        for seed in args.seeds:
            # Cache references by their actual clean bytes and full editing settings.
            common={'clean_sha256':r['clean_sha256'],'prompt':r['prompt'],'seed':seed,'settings':settings,
                    'removal':r.get('removal'),'judge_reference_sha256':r.get('original_clean_sha256',r['clean_sha256'])}
            cleanid=digest(common)[:24]
            for role in ['clean','protected']:
                spec={**common,'role':role,'input_sha256':r['clean_sha256'] if role=='clean' else r['image_sha256']}
                if role=='protected':spec['protection_id']=r['id']
                ident=cleanid if role=='clean' else digest(spec)[:24]
                if ident in seen_tasks:continue
                seen_tasks.add(ident)
                experiment=edit_experiment(r.get('source','unknown'),args.target,r.get('removal'))
                layout=condition_path(r.get('source','unknown'),r.get('method','unknown'),r.get('epsilon'),target=args.target,experiment=experiment,removal=r.get('removal'),seed=seed) if role=='protected' else f'shared_clean_references/target_{path_token(args.target)}/seed_{seed}'
                rec=out/'edits'/layout/f'{ident}.json'
                if existing_paths.get(ident):
                    rec=next((p for p in existing_paths[ident] if valid_record(p,out)),existing_paths[ident][0])
                work.append((root,r,seed,role,spec,ident,cleanid,experiment,layout,rec))
    skipped=sum(valid_record(t[-1],out) for t in work)
    for root,r,seed,role,spec,ident,cleanid,experiment,layout,rec in pending_tasks(work,lambda t: valid_record(t[-1],out),group=lambda t: t[3]):
        start=time.perf_counter()
        try:
            img=Image.open(root/r['clean' if role=='clean' else 'image']).convert('RGB')
            if min(img.size)<64 or any(s%(16 if args.target=='flux' else 8) for s in img.size):
                raise ValueError('Editing dimensions must be >=64 and divisible by 16 for FLUX or 8 for IP2P; normalize inputs explicitly')
            kw=dict(image=img,prompt=r['prompt'],generator=torch.Generator('cpu').manual_seed(seed),
                    num_inference_steps=args.steps,guidance_scale=args.guidance,width=img.width,height=img.height)
            if args.target=='ip2p':kw['image_guidance_scale']=args.image_guidance
            else:kw.update(max_area=img.width*img.height,_auto_resize=False)
            if pipe is None:pipe=load_editor(args.target,args.precision,args.device,args.revision)
            result=pipe(**kw)
            path=f'assets/edits/{layout}/{ident}.png';save_pil(result.images[0],out/path)
            if Image.open(out/path).size!=img.size:raise ValueError('Editor changed dimensions unexpectedly')
            ref=r.get('original_clean',r['clean']);refhash=r.get('original_clean_sha256',r['clean_sha256'])
            q=f'assets/clean/{refhash}.png'
            (out/q).parent.mkdir(parents=True,exist_ok=True)
            copy_verified(root/ref,out/q,refhash)
            write(rec,{'id':ident,'status':'ok','role':role,'image_id':r['image_id'],
                  'source':r.get('source','unknown') if role=='protected' else None,'method':r.get('method','unknown') if role=='protected' else 'clean_reference',
                  'epsilon':r.get('epsilon') if role=='protected' else None,'experiment':experiment if role=='protected' else 'shared_clean_reference',
                  'protection_id':r['id'] if role=='protected' else None,'clean_edit_id':cleanid,
                  'image':path,'image_sha256':sha(out/path),'clean':q,'clean_sha256':refhash,'removal':r.get('removal'),
                  'prompt':r['prompt'],'seed':seed,'settings':settings,'spec':spec,
                  'execution_settings':execution_settings,'settings_role':'cache_identity; actual invocation in execution_settings',
                  'runtime_seconds':time.perf_counter()-start})
            generated+=1
            print('OK edit',role,r['image_id'],seed,flush=True)
        except Exception as e:
            fail+=1;write(rec,{'id':ident,'status':'failed','spec':spec,'execution_settings':execution_settings,'error':str(e),'traceback':traceback.format_exc()})
            print('FAILED edit',ident,str(e),flush=True)
    write(out/'edit_resume_summary.json',{'skipped_completed':skipped,'generated':generated,'failed':fail,'identity_settings':settings,'execution_settings':execution_settings})
    print(f'Editing summary: {skipped} completed outputs kept, {generated} generated, {fail} failed',flush=True)
    if fail:raise RuntimeError(f'{fail} edits failed; rerun to retry')
