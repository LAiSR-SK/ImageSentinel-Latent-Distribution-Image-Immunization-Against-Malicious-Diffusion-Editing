from types import SimpleNamespace as NS
import csv
import pytest
import torch
from reviewlab.common import *
from reviewlab.report import report
from reviewlab.reviewer_report import reviewer_report

@pytest.mark.parametrize('source,target,expected',[
    ('timbrooks/instruct-pix2pix','ip2p','same_model'),
    ('black-forest-labs/FLUX.1-Kontext-dev','flux','same_model'),
    ('instruct_pix2pix','flux','cross_model'),
    ('unrecognized-source','flux','unknown')])
def test_source_aliases(source,target,expected):assert source_relation(source,target)==expected

@pytest.fixture
def judged_run(tmp_path):
    root=tmp_path/'run';save_tensor(torch.ones(1,3,128,128)*.5,root/'a.png');h=sha(root/'a.png')
    p=dict(id='p',status='ok',image_id='i',category='human',method='hmin',source='ip2p',mask='no_mask',epsilon=8,config={'method':'hmin'},prompt='Turn red',image='a.png',image_sha256=h,clean='a.png',clean_sha256=h)
    write(root/'protected/p.json',p)
    for role,ident in [('clean','c'),('protected','e')]:
        write(root/'edits'/f'{ident}.json',dict(id=ident,status='ok',role=role,image_id='i',protection_id='p' if role=='protected' else None,clean_edit_id='c',image='a.png',image_sha256=h,clean='a.png',clean_sha256=h,prompt='Turn red',seed=0,settings={'target':'ip2p'}))
        # Requested edit succeeds for BOTH, but protected output is judged unusable.
        verdict=dict(instruction_success='yes',required_content_preserved='yes',usable_output='yes' if role=='clean' else 'no',reason='Synthetic case')
        write(root/'judgments'/f'{ident}.json',dict(id=ident,status='ok',edit_id=ident,spec={'judge':'test'},verdict=verdict))
    return root

def test_instruction_success_not_reclassified_by_usability(judged_run,tmp_path):
    out=tmp_path/'report';report(NS(roots=[judged_run],out=out,gallery_limit=1))
    rows=list(csv.DictReader((out/'summary.csv').open()));r=next(r for r in rows if r['category']=='ALL')
    assert float(r['conditional_instruction_prevention'])==0
    assert float(r['conditional_protection'])==1
    assert r['direct_definite_edits']=='1'
    assert 'primary_endpoint' in read(out/'report_metadata.json')

def test_conflicting_edit_judgments_rejected(judged_run,tmp_path):
    j=read(judged_run/'judgments/e.json');j['id']='contradiction';j['verdict']['instruction_success']='no'
    write(judged_run/'judgments/contradiction.json',j)
    with pytest.raises(ValueError,match='Conflicting judgments'):
        report(NS(roots=[judged_run],out=tmp_path/'report',gallery_limit=0))

def test_human_quality_configuration_separation(tmp_path):
    root=tmp_path/'human';out=tmp_path/'report';out.mkdir()
    for i,steps in enumerate([40,100]):
        row=dict(task_id=str(i),method='hmin',image_id='i',source='ip2p',epsilon=8,mask='no_mask',category='human',config={'steps':steps},noticeable_difference='no',acceptable_quality='yes',n_raters=3)
        write(root/'human_quality'/f'{i}.json',dict(id=str(i),status='ok',row=row,spec={'protocol':'same'}))
    reviewer_report(out,[root],[],[],[],[],.01)
    rows=list(csv.DictReader((out/'human_quality_summary.csv').open()))
    assert len([r for r in rows if r['category']=='ALL'])==2
    assert len({r['protection_config'] for r in rows})==2

def test_conflicting_human_quality_rejected(tmp_path):
    root=tmp_path/'human';out=tmp_path/'report';out.mkdir()
    for i,answer in enumerate(['yes','no']):
        row=dict(task_id='same',method='hmin',image_id='i',source='ip2p',epsilon=8,mask='no_mask',category='human',config={},noticeable_difference=answer,acceptable_quality='yes',n_raters=3)
        write(root/'human_quality'/f'{i}.json',dict(id=str(i),status='ok',row=row,spec={'protocol':'same'}))
    with pytest.raises(ValueError,match='Conflicting human quality'):
        reviewer_report(out,[root],[],[],[],[],.01)

def test_report_rebuild_discards_stale_conditions(judged_run,tmp_path):
    out=tmp_path/'report';report(NS(roots=[judged_run],out=out,gallery_limit=0))
    assert list((out/'by_condition').rglob('index.html'))
    (out/'plots/stale.png').write_bytes(b'old derived plot')
    # Rebuild from an empty selection: no previous result must remain visible.
    report(NS(roots=[tmp_path/'empty'],out=out,gallery_limit=0))
    assert not list((out/'by_condition').rglob('index.html'))
    assert not list((out/'plots').glob('*.png'))
    assert 'stale.png' not in (out/'index.html').read_text()

def test_report_rejects_missing_clean_pair(judged_run,tmp_path):
    (judged_run/'edits/c.json').unlink()
    with pytest.raises(ValueError,match='Missing paired clean edit'):
        report(NS(roots=[judged_run],out=tmp_path/'report',gallery_limit=0))

def test_direct_and_transfer_comparisons_separate(judged_run,tmp_path):
    from reviewlab.reviewer_report import quality_match
    # Same target, image, settings, budget, seed, metrics; only source/method differ.
    p=read(judged_run/'protected/p.json');p.update(id='p2',method='pca_minus',source='flux',config={'method':'pca_minus'})
    write(judged_run/'protected/p2.json',p)
    e=read(judged_run/'edits/e.json');e.update(id='e2',protection_id='p2');write(judged_run/'edits/e2.json',e)
    for pid,q in [('p',.1),('p2',.2)]:
        write(judged_run/f'metrics/{pid}.json',dict(id=pid,status='ok',stage='quality',protection_id=pid,spec={},values={**{metric:1.0 for metric in METRICS},'LPIPS':q}))
    for eid,d in [('e',.1),('e2',.2)]:
        write(judged_run/f'metrics/{eid}.json',dict(id=eid,status='ok',stage='disruption',protection_id='p' if eid=='e' else 'p2',edit_id=eid,spec={},values={**{metric:1.0 for metric in METRICS},'LPIPS':d}))
    out=tmp_path/'report';report(NS(roots=[judged_run],out=out,gallery_limit=0))
    ss=[r for r in csv.DictReader((out/'summary.csv').open()) if r['category']=='ALL']
    assert {r['experiment'] for r in ss}=={'direct','transfer'}
    # Both singleton experiment groups are nondominated; cross-experiment pooling
    # would incorrectly mark p2 dominated after setting its disruption lower.
    m=read(judged_run/'metrics/e2.json');m['values']['LPIPS']=.05;write(judged_run/'metrics/e2.json',m)
    report(NS(roots=[judged_run],out=out,gallery_limit=0))
    ss=[r for r in csv.DictReader((out/'summary.csv').open()) if r['category']=='ALL']
    assert all(r['pareto_disruption_LPIPS']=='True' for r in ss)
    plots=[p.name for p in (out/'plots').glob('*.png')]
    assert any(p.startswith('direct_') for p in plots) and any(p.startswith('transfer_') for p in plots)
    rows=list(csv.DictReader((out/'per_image.csv').open()))
    for r in rows:r['quality_LPIPS']=.1
    assert quality_match(rows,0.01)==[]
