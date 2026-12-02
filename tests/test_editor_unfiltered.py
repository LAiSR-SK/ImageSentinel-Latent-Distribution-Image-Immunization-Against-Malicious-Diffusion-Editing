"""Targeted loader and orchestration checks; no pretrained models required."""
import sys
from types import SimpleNamespace as NS
import pytest
from PIL import Image
from reviewlab.common import save_pil,write,sha,collect_records
from reviewlab.edit import load_editor,edit

class Generator:
    def __init__(self,*a):pass
    def manual_seed(self,*a):return self

@pytest.fixture
def fake_torch(monkeypatch):
    monkeypatch.setitem(sys.modules,'torch',NS(float16='fp16',bfloat16='bf16',cuda=NS(is_available=lambda:True),Generator=Generator))

@pytest.mark.parametrize('target,precision',[('ip2p','fp16'),('flux','bf16')])
def test_loader_protocol(monkeypatch,fake_torch,target,precision):
    calls=[]
    class Pipeline:
        @classmethod
        def from_pretrained(cls,*a,**kw):calls.append(kw);return cls()
        def __init__(self):self.scheduler=NS(config={})
        def enable_model_cpu_offload(self):pass
        def enable_vae_slicing(self):pass
        def enable_vae_tiling(self):pass
    scheduler=NS(from_config=lambda cfg:NS(config=cfg))
    monkeypatch.setitem(sys.modules,'diffusers',NS(StableDiffusionInstructPix2PixPipeline=Pipeline,FluxKontextPipeline=Pipeline,EulerAncestralDiscreteScheduler=scheduler))
    load_editor(target,precision,'cuda','pinned')
    assert calls[0]['revision']=='pinned'
    if target=='ip2p':
        assert calls[0]['safety_checker'] is None
        assert calls[0]['requires_safety_checker'] is False
    else:assert 'safety_checker' not in calls[0]

@pytest.mark.parametrize('target',['ip2p','flux'])
def test_all_methods_generate_despite_flag(monkeypatch,fake_torch,tmp_path,target):
    import reviewlab.edit as ed
    root=tmp_path/'source';save_pil(Image.new('RGB',(64,64),(70,80,90)),root/'clean.png');h=sha(root/'clean.png')
    methods=['hmin','hmax','pca_minus','pca_plus','editshield_eot_c_official','Diff-Protect','DiffusionGuard','DiffVax']
    for i,m in enumerate(methods):
        write(root/'protected'/f'{i}.json',dict(id=str(i),status='ok',image_id='shared',source='ip2p',method=m,epsilon=None if m in ['DiffVax','editshield_eot_c_official'] else 8,mask='no_mask',config={},category='human',prompt='Turn red',image='clean.png',image_sha256=h,clean='clean.png',clean_sha256=h))
    class Editor:
        def __call__(self,**kw):return NS(images=[kw['image']],nsfw_content_detected=[True])
    monkeypatch.setattr(ed,'load_editor',lambda *a:Editor());monkeypatch.setattr(ed,'runtime',lambda:{'test':True})
    out=tmp_path/'out'
    args=NS(roots=[root],out=out,target=target,precision='fp16' if target=='ip2p' else 'bf16',device='cpu',revision=None,steps=2,guidance=3.5,image_guidance=1.5,seeds=[0],limit=None,dry_run=False)
    edit(args);records=collect_records([out],'edits')
    assert len(records)==9 # eight protected outputs, one shared clean reference
    assert {e['method'] for _,e in records if e['role']=='protected'}==set(methods)
    assert all(e['settings']['safety_checker']==('disabled' if target=='ip2p' else 'not_present') for _,e in records)
    before={p:p.read_bytes() for p in (out/'edits').rglob('*.json')};edit(args)
    assert all(p.read_bytes()==v for p,v in before.items())
