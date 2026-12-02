from types import SimpleNamespace as NS
import csv,json
import numpy as np
from PIL import Image
import pytest
from reviewlab.common import *
from reviewlab.generate import import_images
from reviewlab.edit import edit
from reviewlab.report import report

@pytest.fixture
def imported(tmp_path):
    clean=tmp_path/'clean.png';save_pil(Image.fromarray(np.full((64,64,3),100,dtype=np.uint8)),clean)
    manifest=tmp_path/'manifest.json';write(manifest,dict(schema=1,images=[dict(id='same_original',category='human',prompt='Turn red',clean='clean.png',clean_sha256=sha(clean))]))
    rows=[]
    for mi,method in enumerate(['hmin','hmax']):
        for source in ['ip2p','flux']:
            for eps in [8,16]:
                file=tmp_path/method/source/str(eps)/'same_name.png'
                save_pil(Image.fromarray(np.full((64,64,3),100+1+mi+(eps==16)*2,dtype=np.uint8)),file)
                rows.append(dict(image_id='same_original',method=method,source_model=source,protected_path=str(file),clean_path=str(clean),mask='no_mask',settings_json=json.dumps({'pixel_epsilon_255':eps})))
    path=tmp_path/'import.csv';csv_write(path,rows);out=tmp_path/'run'
    import_images(NS(csv=path,manifest=manifest,out=out))
    return out,path,manifest

def test_identical_names_stay_separate_through_edits_and_report(imported,tmp_path,monkeypatch):
    import reviewlab.edit as ed
    out,_,_=imported;ps=collect_records([out],'protected');assert len(ps)==8
    assert len({p['image'] for _,p in ps})==8
    class Echo:
        def __call__(self,**kw):return NS(images=[kw['image']],nsfw_content_detected=[False])
    monkeypatch.setattr(ed,'load_editor',lambda *a:Echo())
    for target in ['ip2p','flux']:
        edit(NS(roots=[out],out=out,target=target,precision='fp16' if target=='ip2p' else 'nf4',revision=None,steps=2,guidance=3.5,image_guidance=1.5,seeds=[0],device='cpu',limit=None,dry_run=False))
    es=collect_records([out],'edits');assert sum(e['role']=='clean' for _,e in es)==2
    protected=[e for _,e in es if e['role']=='protected'];assert len(protected)==16
    pmap={p['id']:p for _,p in ps}
    for e in protected:
        p=pmap[e['protection_id']]
        assert e['image_sha256']==p['image_sha256']
        assert (e['method'],e['source'],e['epsilon'])==(p['method'],p['source'],p['epsilon'])
        verdict=dict(instruction_success='no' if p['method']=='hmin' else 'yes',required_content_preserved='yes',usable_output='yes',reason='Synthetic isolation test')
        write(out/'judgments'/f'{e["id"]}.json',dict(id=e['id'],status='ok',edit_id=e['id'],spec={'judge':'test'},verdict=verdict))
    for _,e in es:
        if e['role']=='clean':write(out/'judgments'/f'{e["id"]}.json',dict(id=e['id'],status='ok',edit_id=e['id'],spec={'judge':'test'},verdict=dict(instruction_success='yes',required_content_preserved='yes',usable_output='yes',reason='Synthetic')))
    dest=tmp_path/'report';report(NS(roots=[out],out=dest,gallery_limit=0))
    ss=[r for r in csv.DictReader((dest/'summary.csv').open()) if r['category']=='ALL'];assert len(ss)==16
    assert all(float(r['conditional_instruction_prevention'])==(1 if r['method']=='hmin' else 0) for r in ss)
    assert len(list((dest/'by_condition').rglob('index.html')))==16

def test_import_rejects_same_file_under_two_methods(imported,tmp_path):
    _,path,manifest=imported;rows=list(csv.DictReader(path.open()));rows[4]['protected_path']=rows[0]['protected_path'];csv_write(path,rows)
    with pytest.raises(ValueError,match='multiple methods/conditions'):
        import_images(NS(csv=path,manifest=manifest,out=tmp_path/'bad'))
    assert not (tmp_path/'bad').exists()

@pytest.mark.parametrize('field',['method','source','epsilon','protection_id','image_id'])
def test_cross_method_or_condition_edit_links_rejected(field):
    p=dict(id='hmin-id',image_id='one',method='hmin',source='ip2p',epsilon=8,prompt='red',image_sha256='protected',clean_sha256='clean')
    e=dict(role='protected',protection_id='hmin-id',image_id='one',method='hmin',source='ip2p',epsilon=8,prompt='red',settings={},seed=0,clean_sha256='clean')
    c=dict(role='clean',prompt='red',settings={},seed=0,clean_sha256='clean')
    e[field]='wrong'
    with pytest.raises(ValueError,match='mismatch'):validate_edit_pair(e,p,c)
