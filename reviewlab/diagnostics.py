from .phase_log import pending_tasks
"""VAE reconstruction/CLIP diagnostics. Proxies, not proof of semantic erasure."""
from pathlib import Path
import gc,traceback,html
from .common import *

def latent_diagnostics(clean,protected):
    import torch
    a,b=clean.mean.float(),protected.mean.float();v,w=clean.var.float().clamp_min(1e-8),protected.var.float().clamp_min(1e-8)
    return dict(latent_mean_shift_rms=(a-b).square().mean().sqrt().item(),
        latent_logvariance_shift_rms=(v.log()-w.log()).square().mean().sqrt().item(),
        latent_clean_variance=v.mean().item(),latent_protected_variance=w.mean().item(),
        latent_kl_clean_to_protected=(.5*(w.log()-v.log()+(v+(a-b).square())/w-1)).mean().item(),
        latent_kl_protected_to_clean=(.5*(v.log()-w.log()+(w+(a-b).square())/v-1)).mean().item())

def reconstruct(vae,x,mode,seed):
    import torch
    with torch.inference_mode():
        d=vae.encode(x*2-1).latent_dist
        if mode=='mean':z=d.mean
        elif mode=='sample':
            g=torch.Generator(device=x.device).manual_seed(seed);z=d.sample(generator=g)
        else:raise ValueError('Unknown latent mode')
        # Raw AutoencoderKL encode/decode pair: no diffusion scaling/shift.
        y=(vae.decode(z).sample/2+.5).clamp(0,1)
    if not torch.isfinite(y).all():raise FloatingPointError('Nonfinite reconstruction')
    return y,d

def diagnostics(args):
    import torch,piq
    from transformers import CLIPModel,AutoProcessor
    from .methods import load_vae
    from .metrics import calculate
    records=collect_records(args.roots,'protected')
    if args.limit:records=records[:args.limit]
    if not records:raise ValueError('No protections to diagnose')
    unknown=[p['id'] for _,p in records if args.encoder=='source' and p['source'] not in MODELS]
    if unknown:raise ValueError('Unknown source encoder: choose an explicit common --encoder; do not guess sources')
    if args.dry_run:
        print(len(records)*(1+len(args.latent_seeds)),'diagnostic pairs (mean + sampled latent seeds)');return
    out=Path(args.out).resolve();lpips=piq.LPIPS().to(args.device).eval()
    clip=CLIPModel.from_pretrained(args.clip_model,revision=args.clip_revision).to(args.device).eval()
    processor=AutoProcessor.from_pretrained(args.clip_model,revision=args.clip_revision)
    vae=None;loaded=None;fail=0;rows=[];work=[]
    for root,p in records:
        enc=p['source'] if args.encoder=='source' else args.encoder
        modes=[('mean',None)]+[('sample',seed) for seed in args.latent_seeds]
        for mode,seed in modes:
            spec=dict(protection_id=p['id'],input_sha256=p['image_sha256'],clean_sha256=p['clean_sha256'],
                original_sha256=p.get('original_clean_sha256',p['clean_sha256']),encoder=enc,revision=args.revision,
                clip_model=args.clip_model,clip_revision=args.clip_revision,mode=mode,seed=seed,code=code_identity(),runtime=runtime())
            ident=digest(spec)[:24];layout=condition_path(p['source'],p['method'],p.get('epsilon'),target=enc,experiment='reconstruction_'+mode,removal=p.get('removal'),seed=seed)
            path=out/'diagnostics'/layout/f'{ident}.json'
            work.append((root,p,enc,mode,seed,spec,ident,layout,path))
    for root,p,enc,mode,seed,spec,ident,layout,path in pending_tasks(work,lambda t: valid_record(t[-1],out),on_cached=lambda t: rows.append(read(t[-1])['row']),group=lambda t:(t[2],t[3])):
        if loaded!=enc:
            del vae;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            vae=load_vae(enc,args.device,args.revision);loaded=enc
        try:
            x=image_tensor(root/p['clean'],args.device);y=image_tensor(root/p['image'],args.device)
            rx,dx=reconstruct(vae,x,mode,seed or 0);ry,dy=reconstruct(vae,y,mode,seed or 0)
            cx=f'assets/recon/{layout}/{ident}_clean.png';py=f'assets/recon/{layout}/{ident}_protected.png';save_tensor(rx,out/cx);save_tensor(ry,out/py)
            original=root/p.get('original_clean',p['clean'])
            row=dict(protection_id=p['id'],image_id=p['image_id'],category=p['category'],method=p['method'],
                epsilon=p.get('epsilon'),encoder=enc,mode=mode,latent_seed=seed,removal=p.get('removal',{}).get('transform','none'),
                purification_seed=p.get('removal',{}).get('purification_seed'),config=digest(p['config']),**latent_diagnostics(dx,dy))
            for stage,a,b in [('clean_reconstruction',original,out/cx),('protected_reconstruction',original,out/py),('reconstruction_change',out/cx,out/py)]:
                vals,errors=calculate(a,b,lpips,args.device)
                if errors:raise RuntimeError(str(errors))
                row.update({stage+'_'+k:v for k,v in vals.items()})
            imgs=[Image.open(path).convert('RGB') for path in [original,out/cx,out/py,root/p['image']]]
            batch=processor(images=imgs,return_tensors='pt').to(args.device)
            with torch.inference_mode():
                features=clip.get_image_features(**batch);features=features/features.norm(dim=-1,keepdim=True)
                sims=(features@features.T).float().cpu()
            row.update(clip_original_clean_recon=sims[0,1].item(),clip_original_protected_recon=sims[0,2].item(),
                clip_original_protected_input=sims[0,3].item(),clip_reconstruction_drop=(sims[0,1]-sims[0,2]).item())
            write(path,dict(id=ident,status='ok',spec=spec,row=row,image=py,image_sha256=sha(out/py),clean=cx,clean_sha256=sha(out/cx)))
            rows.append(row);print('Diagnosed',p['method'],p['image_id'],mode,seed,flush=True)
        except Exception as ex:
            fail+=1;write(path,dict(id=ident,status='failed',spec=spec,error=str(ex),traceback=traceback.format_exc()))
    diagnostic_report(out,rows)
    if fail:raise RuntimeError(f'{fail} diagnostic tasks failed; see diagnostics/*.json')

def diagnostic_report(out,rows):
    from collections import defaultdict
    from .report import estimate
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    csv_write(out/'diagnostics_per_image.csv',rows)
    keys=['method','encoder','epsilon','mode','removal','purification_seed','config']
    numerical=[k for k in (rows[0] if rows else {}) if k.startswith(('latent_mean_','latent_logvariance_','latent_kl_','clip_','clean_reconstruction_','protected_reconstruction_','reconstruction_change_'))]
    groups=defaultdict(list)
    for r in rows:
        for category in ['ALL',r['category']]:groups[tuple(r[k] for k in keys)+(category,)].append(r)
    summary=[]
    for group,rs in groups.items():
        s=dict(zip(keys+['category'],group))
        for metric in numerical:
            mean,lo,hi,n=estimate([(r['image_id'],r[metric]) for r in rs]);s.update({metric:mean,metric+'_lo':lo,metric+'_hi':hi,metric+'_n_images':n})
        summary.append(s)
    csv_write(out/'diagnostics_summary.csv',summary)
    # Plot descriptive associations separately by encoder and reconstruction mode.
    for encoder,mode in sorted({(r['encoder'],r['mode']) for r in rows}):
        selected=[r for r in rows if r['encoder']==encoder and r['mode']==mode]
        for x in ['latent_mean_shift_rms','latent_logvariance_shift_rms']:
            fig,ax=plt.subplots(figsize=(8,5))
            for method in sorted({r['method'] for r in selected}):
                rs=[r for r in selected if r['method']==method];ax.scatter([r[x] for r in rs],[r['clip_reconstruction_drop'] for r in rs],s=10,label=method,alpha=.5)
            ax.set_xlabel(x);ax.set_ylabel('Clean minus protected reconstruction CLIP similarity');ax.set_title('Descriptive association; not causal semantic-erasure evidence')
            ax.legend(fontsize=5);fig.tight_layout();fig.savefig(out/f'diagnostics_{encoder}_{mode}_{x}.png',dpi=150);plt.close(fig)
    columns=keys+['category','clip_reconstruction_drop','latent_mean_shift_rms','latent_logvariance_shift_rms']
    text='<html><meta charset="utf-8"><h1>Semantic diagnostics</h1><p>Reconstruction and CLIP similarity are imperfect semantic proxies. They do not measure mutual information or establish semantic erasure. Interpret with pixel quality and direct editing judgments.</p><p><a href="diagnostics_per_image.csv">All per-image metrics</a> | <a href="diagnostics_summary.csv">All summary metrics and intervals</a></p><table border="1"><tr>'
    text+=''.join('<th>'+k+'</th>' for k in columns)+'</tr>'
    for r in summary:text+='<tr>'+''.join('<td>'+html.escape(str(r.get(k)))+'</td>' for k in columns)+'</tr>'
    text+='</table>'
    from .reviewer_report import table
    for stage in ['clean_reconstruction','protected_reconstruction','reconstruction_change']:
        text+='<h2>'+stage+': all eight metrics</h2>'+table(summary,keys+['category']+[stage+'_'+m for m in METRICS])
    for p in sorted(out.glob('diagnostics_*.png')):text+='<img width="800" src="'+p.name+'">'
    (out/'diagnostics.html').write_text(text,encoding='utf-8')
