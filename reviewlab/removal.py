from .phase_log import pending_tasks
"""Post-protection removal: paired, method-agnostic, no re-optimization."""
from pathlib import Path
from types import SimpleNamespace as NS
import io,sys,random,shutil,traceback
from .common import *

SUPPORTED=['identity','jpeg95','jpeg85','jpeg75','gaussian0.5','gaussian1','gaussian1.5','resize256','resize384','diffpure25','diffpure50','diffpure100']

def diffusion_runner_class():
    import importlib.util
    path=ROOT/'vendor/diffpure';sys.path.insert(0,str(path))
    spec=importlib.util.spec_from_file_location('review_diffpure',path/'runners/diffpure_guided.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.GuidedDiffusion


def load_purifier(checkpoint_dir,device):
    import torch,yaml
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('Pretrained DiffPure requires CUDA in this runner')
    cfg=yaml.safe_load((ROOT/'vendor/diffpure/configs/imagenet.yml').read_text())
    config=NS(**{k:NS(**v) for k,v in cfg.items()})
    args=NS(t=50,sample_step=1,log_dir='unused_diffpure_logs')
    # Unmodified official constructor and sampler. bs_id=2 suppresses debug disk writes only.
    return diffusion_runner_class()(args,config,device=torch.device(device),model_dir=str(checkpoint_dir))


def transform_tensor(x,name,seed=0,purifier=None):
    import torch
    import torch.nn.functional as F
    if name=='identity':return x.clone()
    if name.startswith('resize') or name.startswith('diffpure'):
        size=int(name[6:]) if name.startswith('resize') else 256
        z=F.interpolate(x,size=(size,size),mode='bilinear',align_corners=False)
        if name.startswith('diffpure'):
            if purifier is None:raise ValueError('DiffPure runner required')
            purifier.args.t=int(name[8:])
            # Identical random stream for paired clean/protected inputs.
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
            z=(purifier.image_editing_sample(z*2-1,bs_id=2,tag='paired')+1)/2
        return F.interpolate(z,size=x.shape[-2:],mode='bilinear',align_corners=False).clamp(0,1)
    if name.startswith('gaussian'):
        from scipy.ndimage import gaussian_filter
        a=x[0].permute(1,2,0).cpu().numpy()
        b=gaussian_filter(a,sigma=(float(name[8:]),float(name[8:]),0),mode='reflect',truncate=3.0)
        return torch.from_numpy(b).permute(2,0,1).unsqueeze(0).contiguous().to(x.device).clamp(0,1)
    if name.startswith('jpeg'):
        arr=np.rint(x[0].permute(1,2,0).cpu().numpy()*255).clip(0,255).astype(np.uint8)
        buf=io.BytesIO();Image.fromarray(arr).save(buf,format='JPEG',quality=int(name[4:]),subsampling=2,optimize=False)
        buf.seek(0);a=np.array(Image.open(buf).convert('RGB'),dtype=np.float32)/255
        return torch.from_numpy(a).permute(2,0,1).unsqueeze(0).contiguous().to(x.device)
    raise ValueError('Unknown removal transform '+name)


def remove(args):
    import torch
    records=collect_records(args.roots,'protected')
    required=set(getattr(args,'require_methods',[]) or [])
    missing=required-{p['method'] for _,p in records}
    if missing:raise ValueError('Missing required methods: '+', '.join(sorted(missing)))
    if args.methods:records=[(r,p) for r,p in records if p['method'] in args.methods.split(',')]
    if not records:raise ValueError('No completed source protections')
    if any(p.get('removal') for _,p in records):raise ValueError('Supply original protection roots, not previously transformed ones')
    if args.limit:records=records[:args.limit]
    if not args.transforms or any(t not in SUPPORTED for t in args.transforms):raise ValueError('Supported transforms: '+','.join(SUPPORTED))
    configs=[]
    for t in dict.fromkeys(args.transforms):
        for seed in (args.purification_seeds if t.startswith('diffpure') else [None]):
            configs.append(dict(transform=t,purification_seed=seed,resize='torch bilinear align_corners=False',
                runtime=runtime(),code=code_identity()))
    if args.dry_run:
        print(len(records)*len(configs),'transformed protection pairs;',len(records),'source protections;',len(configs),'conditions')
        print('Methods:',sorted({p['method'] for _,p in records}));return
    out=Path(args.out).resolve();purifier=None
    if any(c['transform'].startswith('diffpure') for c in configs):
        ckpt=Path(args.checkpoint_dir)/'256x256_diffusion_uncond.pt'
        if not ckpt.is_file():raise FileNotFoundError('Download official checkpoint first: '+str(ckpt))
        checkpoint_hash=sha(ckpt)
        for c in configs:
            if c['transform'].startswith('diffpure'):c.update(checkpoint_sha256=checkpoint_hash,author_commit='985703facc13da38d84bcaf52b3bc5b2ef9906f1',sample_step=1)
        purifier=load_purifier(args.checkpoint_dir,args.device)
    from collections import Counter
    write(out/'removal_plan.json',{'source_protections':len(records),'methods':dict(Counter(p['method'] for _,p in records)),
        'conditions':configs,'expected_transformed_protections':len(records)*len(configs)})
    fail=0;work=[]
    for cfg in configs:
        device=args.device if cfg['transform'].startswith('diffpure') else 'cpu'
        for root,p in records:
            spec=dict(parent_id=p['id'],clean_sha256=p['clean_sha256'],image_sha256=p['image_sha256'],removal=cfg)
            ident=digest(spec)[:24];layout=condition_path(p['source'],p['method'],p.get('epsilon'),experiment='removal',removal=cfg)
            rec=out/'protected'/layout/f'{ident}.json'
            work.append((cfg,device,root,p,spec,ident,layout,rec))
    for cfg,device,root,p,spec,ident,layout,rec in pending_tasks(work,lambda t: valid_record(t[-1],out),group=lambda t:t[0]['transform']):
        try:
            # Cache clean preprocessing across methods/budgets with identical source bytes.
            clean_key=digest(dict(clean=p['clean_sha256'],removal=cfg))[:24]
            clean=f'assets/clean/{clean_key}.png';cache=out/'removal_cache'/f'{clean_key}.json'
            if not valid_record(cache,out):
                y=transform_tensor(image_tensor(root/p['clean'],device),cfg['transform'],cfg['purification_seed'] or 0,purifier)
                if not torch.isfinite(y).all():raise FloatingPointError('Nonfinite clean removal output')
                save_tensor(y,out/clean);write(cache,dict(status='ok',image=clean,image_sha256=sha(out/clean)))
            image=f'assets/protected/{layout}/{ident}.png'
            y=transform_tensor(image_tensor(root/p['image'],device),cfg['transform'],cfg['purification_seed'] or 0,purifier)
            if not torch.isfinite(y).all():raise FloatingPointError('Nonfinite protected removal output')
            save_tensor(y,out/image)
            originals={}
            for key,name in [('clean','original_clean'),('image','original_protected')]:
                rel=f'assets/original/{p[key+"_sha256"]}.png';(out/rel).parent.mkdir(parents=True,exist_ok=True)
                copy_verified(root/p[key],out/rel,p[key+'_sha256'])
                originals[name]=rel;originals[name+'_sha256']=sha(out/rel)
            actual=(image_tensor(out/image)-image_tensor(out/clean)).abs().max().item()
            r={k:p[k] for k in ['image_id','category','prompt','method','source','mask','epsilon']}
            r.update(id=ident,status='ok',parent_id=p['id'],removal=cfg,config={'protection':p['config'],'removal':cfg},
                image=image,image_sha256=sha(out/image),clean=clean,clean_sha256=sha(out/clean),
                max_pixel_change=actual,original_max_pixel_change=p.get('max_pixel_change'),spec=spec,**originals)
            if p.get('png_regeneration'):r['png_regeneration']=p['png_regeneration']
            # epsilon is the ORIGINAL generation budget; removal is not projected into it.
            write(rec,r);print('Removed',cfg['transform'],p['method'],p['image_id'],flush=True)
        except Exception as ex:
            fail+=1;write(rec,dict(id=ident,status='failed',spec=spec,error=str(ex),traceback=traceback.format_exc()))
    if fail:raise RuntimeError(f'{fail} removal tasks failed; rerun to retry')
