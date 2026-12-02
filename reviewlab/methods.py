from __future__ import annotations
import torch
from .authors import pca_components,imagepatriot,editshield_center
from .common import MODELS


def load_vae(source,device,revision=None,editshield=False):
    from diffusers import AutoencoderKL
    if source not in MODELS:raise ValueError('Unsupported source encoder')
    # PCA authors load float32. ImagePatriot authors first load reduced precision,
    # then cast to float32; preserve this difference in the method-specific loader.
    kwargs={'revision':revision} if revision else {}
    vae=AutoencoderKL.from_pretrained(MODELS[source],subfolder='vae',torch_dtype=torch.float32,**kwargs)
    vae=vae.to(device).eval().requires_grad_(False)
    if editshield and device.startswith('cuda'):vae=vae.to(torch.bfloat16)
    return vae


def variants(suite,epsilons=(8,16)):
    if any(e not in [8,16] for e in epsilons):raise ValueError('Study budgets are 8 and 16')
    out=[]
    for eps in epsilons:
        if suite=='baseline':
            for method in ['hmin','hmax','pca_minus','pca_plus']:
                out.append({'method':method,'epsilon':eps,'steps':40 if method.startswith('pca') else 100,
                            'step_size':2/255 if method.startswith('pca') else 1/255,
                            'kappa':1.0,'mask':'no_mask'})
        elif suite=='target':
            for k in [1e-8,0.01,0.1,1.0,10.0]:
                out.append(dict(method='target_ablation',kappa=k,target_mean='zero',covariance='isotropic',epsilon=eps))
            for mean in ['shift_plus','shift_minus','clean']:
                out.append(dict(method='target_ablation',kappa=1.0,target_mean=mean,covariance='isotropic',epsilon=eps))
            for cov in ['fixed_diagonal','clean_diagonal']:
                out.append(dict(method='target_ablation',kappa=1.0,target_mean='zero',covariance=cov,epsilon=eps))
        elif suite=='ablation':
            # Uniform ImagePatriot PGD mechanics for these NEW experimental controls.
            # They are not relabeled as official PCA baseline runs.
            for direction in ['reference_to_pred','pred_to_reference']:
                for k in [1e-8,1.0]:
                    out.append({'method':'ablation','family':'hmin','direction':direction,'reference':'prior',
                                'kappa':k,'component':'full','epsilon':eps})
                for ref in ['prior','clean']:
                    out.append({'method':'ablation','family':'hmax','direction':direction,'reference':ref,
                                'kappa':1.0,'component':'full','epsilon':eps})
            for family in ['hmin','hmax']:
                for component in ['mean_only','variance_only']:
                    out.append({'method':'ablation','family':family,'direction':'reference_to_pred',
                                'reference':'prior' if family=='hmin' else 'clean','kappa':1.0,
                                'component':component,'epsilon':eps})
            for k in [0.01,0.1,10.0]:
                out.append({'method':'ablation','family':'hmin','direction':'reference_to_pred',
                            'reference':'prior','kappa':k,'component':'full','epsilon':eps})
        else:raise ValueError('Unknown suite')
    for v in out:
        v.setdefault('steps',100);v.setdefault('step_size',1/255);v.setdefault('mask','no_mask')
    return out


def label(cfg):
    if cfg['method']=='target_ablation':return 'target__'+str(cfg['kappa'])+'__'+cfg['target_mean']+'__'+cfg['covariance']
    if cfg['method']!='ablation':return cfg['method']
    return '__'.join(str(cfg[k]) for k in ['family','direction','reference','kappa','component'])


def gaussian_kl(pm,pv,qm,qv):
    # Analytic KL for ablation controls. Official baselines use author functions.
    pv=pv.clamp_min(1e-8);qv=qv.clamp_min(1e-8)
    return .5*(torch.log(qv/pv)+(pv+(pm-qm).square())/qv-1).sum()


def ablation_objective(cfg,clean_mean,clean_var):
    def objective(dist):
        mu,var=dist.mean.float(),dist.var.float()
        if cfg['component']=='mean_only':var=clean_var
        if cfg['component']=='variance_only':mu=clean_mean
        if cfg['reference']=='clean':rm,rv=clean_mean,clean_var
        else:rm,rv=torch.zeros_like(mu),torch.full_like(var,cfg['kappa'])
        if cfg['direction']=='reference_to_pred':return gaussian_kl(rm,rv,mu,var)
        return gaussian_kl(mu,var,rm,rv)
    return objective


def protect(x,vae,cfg,seed,scheduler=None):
    method=cfg['method'];ip=imagepatriot();ip.set_seed(seed)
    if method=='editshield_eot_c_official':
        y,history=editshield_center(x,vae,scheduler,cfg['steps'])
        return y,history
    if method.startswith('pca'):
        loss_cls,attack=pca_components()
        class Encoder(torch.nn.Module):
            def forward(self,x):return vae.encode((x-.5)/.5).latent_dist
        result=attack(Encoder(),loss_cls(),x,eps=cfg['epsilon']/255,alpha=cfg['step_size'],
                      t=cfg['steps'],v=1e-8 if method=='pca_minus' else 1.0,
                      reverse_direct=method=='pca_plus')
        y,history=result['x_adv'],result['cost_his']
    elif method in ['hmin','hmax']:
        args=dict(image=x,vae=vae,steps=cfg['steps'],step_size=cfg['step_size'],
                  epsilon=cfg['epsilon']/255,seed=seed)
        if method=='hmin':args['kappa']=cfg['kappa']
        y,_,history=getattr(ip,'attack_'+method)(**args)
    elif method=='target_ablation':
        with torch.no_grad():d=ip.encode_raw_distribution(vae,x)
        rm,rv=target_distribution(cfg,d.mean.detach().float(),d.var.detach().float())
        def obj(dist):
            return ip.diagonal_gaussian_cross_entropy(ref_mean=rm,ref_var=rv,
                pred_mean=dist.mean.float(),pred_var=dist.var.float())
        y,_,history=ip._run_pgd(x,vae,cfg['steps'],cfg['step_size'],cfg['epsilon']/255,
                              False,obj,label(cfg),seed)
    elif method=='ablation':
        with torch.no_grad():d=ip.encode_raw_distribution(vae,x)
        obj=ablation_objective(cfg,d.mean.detach().float(),d.var.detach().float())
        y,_,history=ip._run_pgd(x,vae,cfg['steps'],cfg['step_size'],cfg['epsilon']/255,
                              cfg['family']=='hmax',obj,label(cfg),seed)
    else:raise ValueError('No author implementation for '+method)
    if not torch.isfinite(y).all() or not all(__import__('math').isfinite(v) for v in history):
        raise FloatingPointError('Nonfinite attack output/loss')
    if (y-x).abs().max()>cfg['epsilon']/255+1e-6:raise AssertionError('Pixel budget exceeded')
    return y,history


def target_distribution(cfg,clean_mean,clean_var):
    """Frozen references for Hmin CE controls. Covariance trace is held fixed."""
    k=cfg['kappa'];mode=cfg['target_mean']
    if mode=='zero':mu=torch.zeros_like(clean_mean)
    elif mode=='clean':mu=clean_mean.clone()
    elif mode in ['shift_plus','shift_minus']:
        mu=torch.full_like(clean_mean,(.5 if mode=='shift_plus' else -.5)*k**.5)
    else:raise ValueError('Unknown target mean')
    cov=cfg['covariance']
    if cov=='isotropic':var=torch.full_like(clean_var,k)
    else:
        if cov=='clean_diagonal':shape=clean_var.clamp_min(1e-8)
        elif cov=='fixed_diagonal':
            shape=torch.linspace(.5,1.5,clean_var.shape[1],device=clean_var.device,dtype=clean_var.dtype)[None,:,None,None].expand_as(clean_var)
        else:raise ValueError('Unknown covariance')
        var=k*shape/shape.flatten(1).mean(1).view(-1,1,1,1)
    return mu.detach(),var.detach()
