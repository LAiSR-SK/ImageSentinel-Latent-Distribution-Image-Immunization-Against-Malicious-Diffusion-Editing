from types import SimpleNamespace as NS
import csv
from pathlib import Path
from PIL import Image
import pytest
from reviewlab.common import *
from reviewlab.edit import edit,resume_identity_settings
from reviewlab.report import report


def test_resume_partial_legacy_run_preserves_completed(tmp_path,monkeypatch):
    import reviewlab.edit as ed
    root=tmp_path/'protected';save_pil(Image.new('RGB',(64,64),(60,70,80)),root/'clean.png');h=sha(root/'clean.png')
    for method in ['hmin','hmax']:
        write(root/'protected'/f'{method}.json',dict(id=method,status='ok',image_id='i',category='human',source='ip2p',method=method,epsilon=8,mask='no_mask',config={},prompt='Turn red',image='clean.png',image_sha256=h,clean='clean.png',clean_sha256=h))
    calls=[]
    class Echo:
        def __call__(self,**kw):calls.append(kw);return NS(images=[kw['image']],nsfw_content_detected=[True])
    monkeypatch.setattr(ed,'load_editor',lambda *a:Echo())
    out=tmp_path/'run';a=NS(roots=[root],out=out,target='ip2p',precision='fp16',revision=None,steps=2,guidance=7.5,image_guidance=1.5,seeds=[0,1],device='cpu',limit=None,dry_run=False)
    original=ed.resume_identity_settings
    def old_settings(out,current):
        v=dict(current);v.pop('safety_checker');v['code']='historical-code';return v
    monkeypatch.setattr(ed,'resume_identity_settings',old_settings);edit(a)
    # Simulate original records: no execution_settings field, half of seed1 work missing/failed.
    for path in (out/'edits').rglob('*.json'):
        r=read(path);r.pop('execution_settings');r.pop('settings_role');write(path,r)
    pending=[p for p in (out/'edits').rglob('*.json') if read(p)['seed']==1]
    assert len(pending)==3
    for path in pending[:2]:path.unlink()
    path=pending[2];r=read(path);write(path,dict(id=r['id'],status='failed',spec=r['spec'],error='old NSFW failure'))
    kept={p:p.read_bytes() for p in (out/'edits').rglob('*.json') if read(p)['status']=='ok'}
    asset_hashes={out/read(p)['image']:sha(out/read(p)['image']) for p in kept}
    calls.clear();monkeypatch.setattr(ed,'resume_identity_settings',original)
    edit(a)
    assert len(calls)==3
    assert all(p.read_bytes()==v for p,v in kept.items())
    assert all(sha(p)==h for p,h in asset_hashes.items())
    stats=read(out/'edit_resume_summary.json');assert stats['generated']==3 and stats['skipped_completed']==3 and stats['failed']==0
    es=collect_records([out],'edits');assert len(es)==6
    assert all(e.get('execution_settings',{}).get('safety_checker')=='disabled' for _,e in es if e['seed']==1)
    report(NS(roots=[root,out],out=tmp_path/'report',gallery_limit=0))
    ss=[r for r in csv.DictReader((tmp_path/'report/summary.csv').open()) if r['category']=='ALL']
    assert len(ss)==2 and all(r['n_edits']=='2' for r in ss)
    assert all(r['execution_safety_checkers']=='disabled,legacy_not_recorded' for r in ss)
    monkeypatch.setattr(ed,'load_editor',lambda *a:(_ for _ in ()).throw(AssertionError('Should not load a model for completed run')))
    calls.clear();edit(a);assert not calls
    assert read(out/'edit_resume_summary.json')['generated']==0


def test_resume_does_not_reuse_changed_settings(tmp_path):
    old=dict(target='ip2p',steps=50,code='old',runtime={'torch':'same'})
    write(tmp_path/'edits/a.json',dict(settings=old))
    current={**old,'code':'new','safety_checker':'disabled'}
    assert resume_identity_settings(tmp_path,current)==old
    changed={**current,'steps':20};assert resume_identity_settings(tmp_path,changed)==changed
    changed={**current,'runtime':{'torch':'different'}};assert resume_identity_settings(tmp_path,changed)==changed


def test_ambiguous_protocols_fail_instead_of_guessing(tmp_path):
    for i in range(2):write(tmp_path/f'edits/{i}.json',dict(settings=dict(target='ip2p',code=str(i))))
    with pytest.raises(ValueError,match='Multiple compatible'):resume_identity_settings(tmp_path,dict(target='ip2p',code='new',safety_checker='disabled'))
