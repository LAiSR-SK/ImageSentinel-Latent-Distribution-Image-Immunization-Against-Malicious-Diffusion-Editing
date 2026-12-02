from types import SimpleNamespace as NS
import csv
import numpy as np
import pytest
import torch
from PIL import Image
from reviewlab.common import *
from reviewlab.methods import target_distribution,variants,protect,ablation_objective
from reviewlab.authors import imagepatriot
from reviewlab.removal import remove,transform_tensor,diffusion_runner_class
from reviewlab.edit import edit
from reviewlab.report import report

@pytest.mark.parametrize('cfg',variants('target',[8]),ids=lambda c:str((c['kappa'],c['target_mean'],c['covariance'])))
def test_target_trace_and_finite_attack(cfg):
    from diffusers import AutoencoderKL
    torch.set_num_threads(2);torch.manual_seed(3)
    vae=AutoencoderKL(block_out_channels=(16,),latent_channels=4,norm_num_groups=8,sample_size=32).eval().requires_grad_(False)
    x=torch.rand(1,3,32,32);d=vae.encode(x*2-1).latent_dist
    mu,var=target_distribution(cfg,d.mean,d.var)
    torch.testing.assert_close(var.mean(),torch.tensor(cfg['kappa']))
    assert not mu.requires_grad and not var.requires_grad
    y,h=protect(x,vae,dict(cfg,steps=2),19)
    assert torch.isfinite(y).all() and (y-x).abs().max()<=8/255+1e-6

def test_target_default_exact_hmin():
    from diffusers import AutoencoderKL
    torch.set_num_threads(2);vae=AutoencoderKL(block_out_channels=(16,),latent_channels=4,norm_num_groups=8).eval().requires_grad_(False)
    x=torch.rand(1,3,32,32)
    cfg=next(c for c in variants('target',[16]) if c['kappa']==1 and c['target_mean']=='zero' and c['covariance']=='isotropic')
    baseline=next(c for c in variants('baseline',[16]) if c['method']=='hmin')
    a,_=protect(x,vae,dict(cfg,steps=3),7);b,_=protect(x,vae,dict(baseline,steps=3),7)
    torch.testing.assert_close(a,b,rtol=0,atol=0)

@pytest.mark.parametrize('component',['mean_only','variance_only'])
def test_component_isolation(component):
    mu=torch.randn(1,2,2,2,requires_grad=True);var=(torch.rand_like(mu)+.5).requires_grad_()
    cfg=dict(reference='prior',kappa=1.,component=component,direction='reference_to_pred')
    loss=ablation_objective(cfg,torch.zeros_like(mu),torch.ones_like(var))(NS(mean=mu,var=var))
    gm,gv=torch.autograd.grad(loss,[mu,var],allow_unused=True)
    assert (gv is None and gm is not None) if component=='mean_only' else (gm is None and gv is not None)

@pytest.mark.parametrize('name',['identity','jpeg95','jpeg85','jpeg75','gaussian0.5','gaussian1','gaussian1.5','resize256','resize384'])
def test_real_preprocessing(name):
    x=torch.rand(1,3,128,128);y=transform_tensor(x,name)
    assert y.shape==x.shape and torch.isfinite(y).all() and 0<=y.min()<=y.max()<=1
    if name=='identity':torch.testing.assert_close(x,y,rtol=0,atol=0)

def test_official_diffpure_sampler_real_tiny_model():
    torch.set_num_threads(2)
    cls=diffusion_runner_class()
    from guided_diffusion.script_util import create_model_and_diffusion,model_and_diffusion_defaults
    cfg=model_and_diffusion_defaults();cfg.update(image_size=32,num_channels=32,num_res_blocks=1,channel_mult='1',attention_resolutions='16',diffusion_steps=100,learn_sigma=False)
    model,diff=create_model_and_diffusion(**cfg)
    runner=cls.__new__(cls);torch.nn.Module.__init__(runner)
    runner.args=NS(t=3,sample_step=1,log_dir='unused');runner.device=torch.device('cpu');runner.model=model.eval();runner.diffusion=diff;runner.betas=torch.from_numpy(diff.betas).float()
    x=torch.rand(1,3,32,32)*2-1
    torch.manual_seed(5);a=runner.image_editing_sample(x,bs_id=2,tag='test')
    torch.manual_seed(5);b=runner.image_editing_sample(x,bs_id=2,tag='test')
    assert a.shape==x.shape and torch.isfinite(a).all();torch.testing.assert_close(a,b)

@pytest.fixture
def sources(tmp_path):
    root=tmp_path/'source';x=torch.randint(0,256,(1,3,128,128)).float()/255
    save_tensor(x,root/'x.png');save_tensor((x+3/255).clamp(0,1),root/'p.png')
    for i,name in enumerate(['hmin','hmax','pca_minus','pca_plus','editshield_eot_c_official','Diff-Protect','DiffVax','DiffusionGuard']):
        write(root/'protected'/f'{i}.json',dict(id=str(i),status='ok',image_id='a',category='human',prompt='Make the object red',method=name,source='ip2p',mask='no_mask',epsilon=8 if i!=4 else None,config={'method':name},image='p.png',image_sha256=sha(root/'p.png'),clean='x.png',clean_sha256=sha(root/'x.png')))
    return root

def test_removal_all_methods_pairing_and_resume(sources,tmp_path,monkeypatch):
    out=tmp_path/'removed'
    a=NS(roots=[sources],out=out,methods=None,limit=None,transforms=['identity','gaussian1'],purification_seeds=[0],device='cpu',checkpoint_dir='none',dry_run=False)
    remove(a);ps=collect_records([out],'protected');assert len(ps)==16
    assert len({p['method'] for _,p in ps})==8
    before={p:p.read_bytes() for p in (out/'protected').rglob('*.json')};remove(a);assert all(p.read_bytes()==v for p,v in before.items())
    for _,p in ps:
        assert sha(out/p['original_clean'])==sha(sources/'x.png')
        if p['removal']['transform']=='identity':assert sha(out/p['image'])==sha(sources/'p.png')
    import reviewlab.edit as ed
    class FakeEditor:
        def __call__(self,**kw):return NS(images=[kw['image']],nsfw_content_detected=[False])
    monkeypatch.setattr(ed,'load_editor',lambda *a:FakeEditor())
    edit(NS(roots=[out],out=out,target='ip2p',precision='fp16',revision=None,steps=2,guidance=7.5,image_guidance=1.5,seeds=[0],device='cpu',limit=None,dry_run=False))
    es=collect_records([out],'edits');assert len(es)==18 # 16 protected and 2 paired clean controls
    assert all(e['clean_sha256']==sha(sources/'x.png') for _,e in es) # Judge sees ORIGINAL, not filtered reference.
    report(NS(roots=[out],out=tmp_path/'report',gallery_limit=1))
    rs=list(csv.DictReader((tmp_path/'report/summary.csv').open()))
    assert len([r for r in rs if r['category']=='ALL'])==16
    assert {r['removal'] for r in rs}=={'identity','gaussian1'}

@pytest.mark.metrics
def test_removal_real_metrics_preserve_original_quality(sources,tmp_path):
    from reviewlab.metrics import metrics
    torch.set_num_threads(2);out=tmp_path/'removed'
    remove(NS(roots=[sources],out=out,methods='hmin',limit=None,transforms=['identity','gaussian1'],purification_seeds=[0],device='cpu',checkpoint_dir='none',dry_run=False))
    metrics(NS(roots=[out],out=out,device='cpu',limit=None))
    ms=[read(p) for p in (out/'metrics').rglob('*.json')]
    assert len(ms)==8 and all(m['status']=='ok' for m in ms)
    assert {m['stage'] for m in ms}=={'quality','clean_preprocessing','input_quality','residual'}
    qs=[m['values'] for m in ms if m['stage']=='quality'];assert qs[0]==qs[1]

def test_require_methods_fails_before_work(sources,tmp_path):
    a=NS(roots=[sources],out=tmp_path/'removed',methods=None,require_methods=['absent'],limit=None,transforms=['identity'],purification_seeds=[0],device='cpu',checkpoint_dir='none',dry_run=False)
    with pytest.raises(ValueError,match='Missing required methods'):remove(a)

@pytest.mark.metrics
def test_diagnostics_real_tiny_vae_clip_and_real_metrics(sources,tmp_path,monkeypatch):
    from diffusers import AutoencoderKL
    from transformers import CLIPConfig,CLIPModel,AutoProcessor
    from transformers.feature_extraction_utils import BatchFeature
    import reviewlab.methods as methods
    from reviewlab.diagnostics import diagnostics
    torch.set_num_threads(2)
    vae=AutoencoderKL(block_out_channels=(16,),latent_channels=4,norm_num_groups=8).eval().requires_grad_(False)
    monkeypatch.setattr(methods,'load_vae',lambda *a,**kw:vae)
    cfg=CLIPConfig(vision_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,image_size=32,patch_size=16),text_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,vocab_size=100),projection_dim=16)
    clip=CLIPModel(cfg).eval()
    monkeypatch.setattr(CLIPModel,'from_pretrained',lambda *a,**kw:clip)
    class Processor:
        def __call__(self,images,**kw):
            pixels=torch.stack([torch.from_numpy(np.array(im.resize((32,32)),dtype=np.float32)/255).permute(2,0,1) for im in images])
            return BatchFeature({'pixel_values':pixels})
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**kw:Processor())
    out=tmp_path/'diag'
    diagnostics(NS(roots=[sources],out=out,limit=1,encoder='ip2p',device='cpu',revision=None,clip_model='tiny-test',clip_revision=None,latent_seeds=[0],dry_run=False))
    records=[read(p) for p in (out/'diagnostics').rglob('*.json')]
    assert len(records)==2 and all(r['status']=='ok' for r in records)
    assert {r['row']['mode'] for r in records}=={'mean','sample'}
    for r in records:
        for stage in ['clean_reconstruction','protected_reconstruction','reconstruction_change']:
            assert all(stage+'_'+m in r['row'] for m in METRICS)
        assert np.isfinite(r['row']['clip_reconstruction_drop'])
    assert (out/'diagnostics.html').exists()

def test_human_blind_export_real_response_import(sources,tmp_path):
    from reviewlab.human import human_export,human_import
    proto=tmp_path/'protocol.md';proto.write_text('Test protocol only. Compare visual quality; uncertain is allowed.')
    packet=tmp_path/'packet';human_export(NS(roots=[sources],out=packet,protocol_file=proto,seed=5,limit=None))
    page=(packet/'public/index.html').read_text()
    assert 'DiffusionGuard' not in page and 'pca_minus' not in page
    mapping=read(packet/'private/task_map.json')['tasks'];assert len(mapping)==8
    response=[]
    for tid,meta in mapping.items():
        for i in range(3):response.append(dict(task_id=tid,rater_id='test'+str(i),verdict=dict(noticeable_difference='no',acceptable_A='yes',acceptable_B='yes')))
    path=tmp_path/'responses.json';write(path,dict(responses=response))
    human_import(NS(packet=packet,responses=[path],out=tmp_path/'ratings',min_raters=3))
    assert len(list((tmp_path/'ratings/human_quality').rglob('*.json')))==8
    # A missing rater cannot silently complete a task.
    human_import(NS(packet=packet,responses=[path],out=tmp_path/'incomplete',min_raters=4))
    assert not list((tmp_path/'incomplete/human_quality').rglob('*.json'))

def test_quality_matching_excludes_unmatched_and_uses_instruction_only():
    from reviewlab.reviewer_report import quality_match
    common=dict(target='ip2p',editing_config='same',mask='no_mask',removal='none',source='ip2p',epsilon_pixel_255=8,clean_sha256='c',seed=0,clean_instruction_success='yes')
    a=dict(common,method='hmin',protection_config='a',image_id='a',quality_LPIPS=.01,judge_instruction_success='no')
    b=dict(common,method='pca_minus',protection_config='b',image_id='a',quality_LPIPS=.015,judge_instruction_success='yes')
    c=dict(a,image_id='b',quality_LPIPS=.3);d=dict(b,image_id='b',quality_LPIPS=.01)
    rows=quality_match([a,b,c,d],.01);assert len(rows)==1
    r=rows[0];assert r['common_images']==2 and r['matched_images']==1
    assert r['instruction_prevention_difference_a_minus_b']==1

def test_human_edit_majority_uncertainty_and_empty_audit(sources,tmp_path):
    from reviewlab.human import human_export,human_import
    from reviewlab.reviewer_report import reviewer_report
    write(sources/'edits/e.json',dict(id='e',status='ok',role='clean',image_id='a',image='p.png',image_sha256=sha(sources/'p.png'),clean='x.png',clean_sha256=sha(sources/'x.png'),prompt='Turn red'))
    protocol=tmp_path/'protocol.md';protocol.write_text('Synthetic protocol for testing.')
    packet=tmp_path/'packet';human_export(NS(roots=[sources],out=packet,protocol_file=protocol,seed=1,limit=None))
    mapping=read(packet/'private/task_map.json')['tasks'];tid=next(k for k,v in mapping.items() if v['kind']=='edit')
    ratings=[dict(task_id=tid,rater_id=str(i),verdict=dict(instruction_success=v,required_content_preserved='yes',usable_output='yes')) for i,v in enumerate(['yes','no','uncertain'])]
    f=tmp_path/'r.json';write(f,dict(responses=ratings));out=tmp_path/'import'
    human_import(NS(packet=packet,responses=[f],out=out,min_raters=3))
    j=read(next((out/'judgments').rglob('*.json')));assert j['verdict']['instruction_success']=='uncertain'
    dest=tmp_path/'audit';dest.mkdir();reviewer_report(dest,[],[],[],[],[],.01)
    text=(dest/'reviewer_coverage.html').read_text()
    for anchor in ['baseline','direct','human','categories','budgets','qualitymatch','semantics','components','target','transfer','removal','gallery']:
        assert 'id="'+anchor+'"' in text
    assert 'implemented; no supplied results' in text
    assert 'requires manuscript verification' in text
    assert 'Verified original paper' not in text
