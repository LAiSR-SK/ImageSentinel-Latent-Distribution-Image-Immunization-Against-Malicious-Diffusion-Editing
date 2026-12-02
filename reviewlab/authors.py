"""Load audited author functions without executing GPU/path-specific module globals.
The source files in vendor/ are unmodified. AST extraction retains function bodies.
"""
import ast, types
from .common import ROOT

def extract(path,names,namespace):
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Missing upstream definition')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace

def pca_components():
    import torch
    from tqdm import tqdm
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    ns={'torch':torch,'nn':torch.nn,'DiagonalGaussianDistribution':DiagonalGaussianDistribution}
    extract(ROOT/'vendor/pca/loss.py',['PosteriorCollapseLoss'],ns)
    import time
    ns.update({'time':time,'tqdm':tqdm,'VAE':object})
    extract(ROOT/'vendor/pca/vae_attack.py',['attack'],ns)
    return ns['PosteriorCollapseLoss'], ns['attack']

def imagepatriot():
    import importlib.util
    p=ROOT/'vendor/imagepatriot/gaussian_ce_immunization.py'
    spec=importlib.util.spec_from_file_location('imagepatriot_author',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def editshield_embedding(vae,scheduler,device,dtype):
    import torch
    ns={'torch':torch,'vae':vae,'noise_scheduler':scheduler,'device':device,'weight_dtype':dtype}
    extract(ROOT/'vendor/editshield/Functions.py',['get_emb'],ns)
    return ns['get_emb']

def editshield_center(x,vae,scheduler,steps=30):
    """EOT_Center.py optimization verbatim in mathematical operations.
    Input preprocessing is shared; its crop is an identity on our square inputs.
    NO epsilon projection, normalization, or substitute paper loss is added.
    """
    import torch
    import torch.nn.functional as F
    get_emb=editshield_embedding(vae,scheduler,x.device,next(vae.parameters()).dtype)
    original_data=x.clone();perturbed_images=x.detach().clone();tgt_images=x.detach().clone()
    tgt_emb=get_emb(tgt_images).detach().clone()
    optimizer=torch.optim.Adam([perturbed_images])
    history=[]
    for step in range(steps):
        perturbed_images.requires_grad=True
        img_emb=get_emb(perturbed_images)
        optimizer.zero_grad()
        loss_perceptual=0.1*F.mse_loss(perturbed_images,original_data)
        loss_mse=-F.mse_loss(img_emb.float(),tgt_emb.float())
        loss=loss_mse+loss_perceptual
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite EditShield loss')
        loss.backward();optimizer.step();history.append(loss.item())
    return perturbed_images.detach().clamp(0,1),history
