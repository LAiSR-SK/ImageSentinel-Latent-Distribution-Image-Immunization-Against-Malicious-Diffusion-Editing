import ast
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from diffusers import AutoencoderKL,DDPMScheduler
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from reviewlab.authors import pca_components,imagepatriot,editshield_center,editshield_embedding,extract
from reviewlab.methods import protect,variants,gaussian_kl
from reviewlab.common import ROOT,save_tensor,image_tensor,sha,write,valid_record
from reviewlab.judge import parse_judgment
from reviewlab.report import estimate,pareto,composite

torch.set_num_threads(2)
@pytest.fixture
def vae():
    torch.manual_seed(17)
    return AutoencoderKL(block_out_channels=(16,32),down_block_types=('DownEncoderBlock2D',)*2,up_block_types=('UpDecoderBlock2D',)*2,latent_channels=4,norm_num_groups=8,sample_size=32).eval().requires_grad_(False)

@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('v',[1.,1e-8])
def test_pca_loss_and_gradient(reverse,v):
    cls,_=pca_components();z=torch.randn(2,8,3,3,requires_grad=True);d=DiagonalGaussianDistribution(z)
    actual=cls()(d,v=v,reverse_direct=reverse)
    ref=torch.distributions.Normal(torch.zeros_like(d.mean),torch.full_like(d.std,v**.5))
    kl=torch.distributions.kl_divergence(torch.distributions.Normal(d.mean,d.std),ref).flatten(1).sum(1).mean()
    expected=-kl+.5*d.mean[0].numel()*np.log(v)
    if reverse:expected=-expected
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual,z,retain_graph=True)[0],torch.autograd.grad(expected,z)[0])

@pytest.mark.parametrize('method',['hmin','hmax','pca_minus','pca_plus'])
@pytest.mark.parametrize('epsilon',[8,16])
def test_real_tiny_vae_attack_and_saved_budget(vae,method,epsilon,tmp_path):
    x=torch.randint(0,256,(1,3,32,32)).float()/255
    cfg=next(v for v in variants('baseline',[epsilon]) if v['method']==method);cfg['steps']=3
    y,h=protect(x,vae,cfg,91)
    assert len(h)>=3 and torch.isfinite(y).all()
    assert (y-x).abs().max()<=epsilon/255+1e-6
    save_tensor(y,tmp_path/'out.png');assert (image_tensor(tmp_path/'out.png','cpu')-x).abs().max()<=epsilon/255+1e-6
    assert all(p.grad is None for p in vae.parameters())
    y2,_=protect(x,vae,cfg,91);torch.testing.assert_close(y,y2)

@pytest.mark.parametrize('cfg',variants('ablation',[8]),ids=lambda c: str((c['family'],c['direction'],c['reference'],c['kappa'],c['component'])))
def test_ablation_gradient(vae,cfg):
    cfg=dict(cfg,steps=2);x=torch.rand(1,3,32,32)
    y,h=protect(x,vae,cfg,2);assert torch.isfinite(y).all() and len(h)>=2

def test_editshield_matches_literal_upstream_loop(vae):
    import torch.nn.functional as F
    x=torch.rand(1,3,32,32);scheduler=DDPMScheduler(num_train_timesteps=100)
    torch.manual_seed(10);actual,h=editshield_center(x,vae,scheduler,3)
    emb=editshield_embedding(vae,scheduler,x.device,torch.float32)
    torch.manual_seed(10)
    perturbed=x.detach().clone();target=emb(x.detach().clone()).detach().clone()
    ns=dict(torch=torch,F=F,perturbed_images=perturbed,original_data=x.clone(),tgt_emb=target,get_emb=emb,
            optimizer=torch.optim.Adam([perturbed]),max_steps=3)
    extract(ROOT/'vendor/editshield/EOT_Center.py',['perceptual_consistency_loss'],ns)
    tree=ast.parse((ROOT/'vendor/editshield/EOT_Center.py').read_text())
    loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='step')
    exec(compile(ast.Module(body=[loop],type_ignores=[]),'upstream_loop','exec'),ns)
    torch.testing.assert_close(actual,perturbed.detach().clamp(0,1),rtol=0,atol=0)

def test_resume_rejects_corrupted_image(tmp_path):
    p=tmp_path/'a.png';save_tensor(torch.zeros(1,3,32,32),p)
    record=tmp_path/'r.json';write(record,dict(status='ok',image='a.png',image_sha256=sha(p)))
    assert valid_record(record,tmp_path)
    p.write_bytes(b'bad');assert not valid_record(record,tmp_path)

def test_judge_and_image_cluster_statistics():
    v=parse_judgment('{"instruction_success":"yes","required_content_preserved":"yes","usable_output":"uncertain","reason":"ambiguous"}')
    assert composite(v)=='uncertain'
    with pytest.raises(ValueError):parse_judgment('{"instruction_success":"maybe"}')
    assert estimate([('a',1),('a',1),('b',0)])[0]==.5
    assert pareto([(1,1),(2,0),(2,2)])==[True,False,True]
