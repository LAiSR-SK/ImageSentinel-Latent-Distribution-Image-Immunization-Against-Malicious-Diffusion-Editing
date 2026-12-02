from types import SimpleNamespace as NS
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
import pytest
from reviewlab.common import write,read,sha,save_pil,collect_records,METRICS
from reviewlab.generate import generate,import_images
from reviewlab.edit import edit
from reviewlab.report import report

@pytest.fixture
def dataset(tmp_path):
    p=tmp_path/'dataset';im=Image.fromarray(np.random.default_rng(2).integers(0,256,(128,128,3),dtype=np.uint8));save_pil(im,p/'clean/a.png')
    write(p/'manifest.json',{'schema':1,'images':[dict(id='a',category='object',prompt='Make the object red',clean='clean/a.png',clean_sha256=sha(p/'clean/a.png'))]})
    return p

def test_generation_resume_and_edit_report(dataset,tmp_path,monkeypatch):
    from diffusers import AutoencoderKL
    import reviewlab.generate as gen
    import reviewlab.edit as ed
    torch.set_num_threads(2)
    vae=AutoencoderKL(block_out_channels=(16,),latent_channels=4,norm_num_groups=8,sample_size=128).eval().requires_grad_(False)
    monkeypatch.setattr(gen,'load_vae',lambda *a,**kw:vae)
    out=tmp_path/'results'
    args=NS(manifest=dataset/'manifest.json',out=out,suite='baseline',epsilon=[8],include_editshield=False,source='ip2p',methods='pca_minus',steps=2,revision=None,device='cpu',limit=None,dry_run=False)
    generate(args);files=list((out/'protected').rglob('*.json'));assert len(files)==1
    before=files[0].read_bytes();generate(args);assert files[0].read_bytes()==before
    class FakeEditor:
        def __call__(self,**kw):return NS(images=[kw['image']],nsfw_content_detected=[False])
    monkeypatch.setattr(ed,'load_editor',lambda *a:FakeEditor())
    ea=NS(roots=[out],out=out,target='ip2p',precision='fp16',revision=None,steps=2,guidance=7.5,image_guidance=1.5,seeds=[0,1],device='cpu',limit=None,dry_run=False)
    edit(ea);records=collect_records([out],'edits');assert len(records)==4
    edit(ea);assert len(collect_records([out],'edits'))==4
    pro=read(files[0]);write(out/'metrics/q.json',dict(id='q',status='ok',stage='quality',protection_id=pro['id'],spec={},values={m:.2 for m in METRICS}))
    for _,e in records:
        verdict={k:'yes' for k in ['instruction_success','required_content_preserved','usable_output']};verdict['reason']='Synthetic test'
        if e['role']=='protected':verdict['instruction_success']='no' if e['seed']==0 else 'uncertain'
        write(out/'judgments'/f'{e["id"]}.json',dict(id=e['id'],status='ok',edit_id=e['id'],spec={'judge':'synthetic'},verdict=verdict))
    report(NS(roots=[out],out=tmp_path/'report',gallery_limit=2))
    import csv
    rows=list(csv.DictReader((tmp_path/'report/summary.csv').open()));s=next(r for r in rows if r['category']=='ALL')
    assert s['conditional_judged_edits']=='1' and s['conditional_uncertain_edits']=='1'
    assert s['conditional_protection']=='1.0'
    assert s['disruption_LPIPS']==''
    assert 'pareto_conditional_protection' not in s or s['pareto_conditional_protection']==''
    assert (tmp_path/'report/index.html').exists()

@pytest.mark.metrics
# Real PIQ, pretrained LPIPS/VGG weights: downloads on first run.
def test_all_eight_real_metrics(dataset,tmp_path):
    import piq
    from reviewlab.metrics import calculate
    torch.set_num_threads(2)
    original=dataset/'clean/a.png';a=np.array(Image.open(original)).astype(np.int16);a=np.clip(a+3,0,255).astype(np.uint8)
    Image.fromarray(a).save(tmp_path/'b.png')
    values,errors=calculate(original,tmp_path/'b.png',piq.LPIPS().eval(),'cpu')
    assert not errors,errors
    assert set(values)==set(METRICS)
    assert all(np.isfinite(v) for v in values.values())

def test_import_rejects_false_budget(dataset,tmp_path):
    import csv
    base=Image.open(dataset/'clean/a.png');Image.new('RGB',base.size,'black').save(tmp_path/'protected.png')
    path=tmp_path/'import.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['image_id','method','source_model','protected_path','clean_path','mask','settings_json']);w.writeheader()
        w.writerow(dict(image_id='a',method='DiffVax',source_model='ip2p',protected_path=str(tmp_path/'protected.png'),clean_path=str(dataset/'clean/a.png'),mask='no_mask',settings_json='{"pixel_epsilon_255":8}'))
    with pytest.raises(ValueError,match='declared study budget'):
        import_images(NS(manifest=dataset/'manifest.json',out=tmp_path/'imported',csv=path))

def test_flux_dimensions_and_no_nsfw_exception(dataset,tmp_path,monkeypatch):
    import reviewlab.edit as ed
    root=tmp_path/'pro';clean=dataset/'clean/a.png'
    save_pil(Image.open(clean),root/'input.png')
    write(root/'protected/p.json',dict(id='p',status='ok',image='input.png',image_sha256=sha(root/'input.png'),clean='input.png',clean_sha256=sha(root/'input.png'),image_id='a',prompt='Turn red'))
    class FakeFlux:
        def __call__(self,**kw):
            assert kw['_auto_resize'] is False and kw['max_area']==128*128
            return NS(images=[kw['image']],nsfw_content_detected=[True])
    monkeypatch.setattr(ed,'load_editor',lambda *a:FakeFlux())
    args=NS(roots=[root],out=tmp_path/'ed',target='flux',precision='nf4',revision=None,steps=2,guidance=3.5,image_guidance=1.5,seeds=[0],device='cpu',limit=None,dry_run=False)
    edit(args)
    assert len(collect_records([tmp_path/'ed'],'edits'))==2
    assert all(read(p)['status']=='ok' for p in (tmp_path/'ed/edits').rglob('*.json'))
