import json
from types import SimpleNamespace as NS
import pytest
from reviewlab.common import METRICS,write,read,valid_record,complete_metrics,valid_metric_record,collect_records
from test_object_repair import setup,fix


def test_sync_before_copy_rejected_without_metadata_changes(tmp_path,monkeypatch):
    args=setup(tmp_path);monkeypatch.chdir(tmp_path);args.sync_only=True;args.apply=True
    before={p:p.read_bytes() for p in (tmp_path/'runs').rglob('*.json')}
    with pytest.raises(ValueError,match='object protections missing'):fix.repair(args)
    assert all(p.read_bytes()==b for p,b in before.items())


def test_sync_validates_copied_assets(tmp_path,monkeypatch):
    args=setup(tmp_path);monkeypatch.chdir(tmp_path);args.apply=True;fix.repair(args)
    records=collect_records(['runs/existing'],'protected')
    root,obj=next((r,p) for r,p in records if p['category']=='object')
    (root/obj['image']).unlink()
    args.sync_only=True
    with pytest.raises(ValueError,match='missing/corrupt'):fix.repair(args)


def test_failed_import_record_does_not_crash_condition_lookup(tmp_path,monkeypatch):
    args=setup(tmp_path);monkeypatch.chdir(tmp_path)
    write(tmp_path/'runs/existing/protected/failed.json',{'id':'failed','status':'failed','spec':{}})
    fix.repair(args) # check-only succeeds, failed record remains unmodified


def test_all_eight_metrics_required(tmp_path):
    path=tmp_path/'metric.json'
    r={'status':'ok','values':{'LPIPS':.1}}
    write(path,r);assert not complete_metrics(r);assert not valid_metric_record(path)
    r['values']={m:1.0 for m in METRICS};r['values']['PSNR']='inf'
    write(path,r);assert complete_metrics(r);assert valid_metric_record(path)
    r['status']='partial';assert not complete_metrics(r)
    path.write_text('{broken');assert not valid_metric_record(path)


def test_corrupt_edit_retried_without_rewriting_completed(tmp_path,monkeypatch):
    setup(tmp_path);monkeypatch.chdir(tmp_path)
    import reviewlab.edit as ed
    class Echo:
        def __call__(self,**kw):return NS(images=[kw['image']])
    monkeypatch.setattr(ed,'load_editor',lambda *a:Echo())
    args=NS(roots=['runs/existing'],out='runs/comparison/flux',target='flux',precision='bf16',revision=None,steps=2,guidance=3.5,image_guidance=1.5,seeds=[0],device='cpu',limit=None,dry_run=False)
    ed.edit(args)
    files=list((tmp_path/'runs/comparison/flux/edits').rglob('*.json'))
    broken=files[0];broken.write_text('{broken')
    assert not valid_record(broken,tmp_path/'runs/comparison/flux')
    kept={p:p.read_bytes() for p in files[1:]}
    ed.edit(args)
    assert read(broken)['status']=='ok'
    assert all(p.read_bytes()==b for p,b in kept.items())
    assert read(tmp_path/'runs/comparison/flux/edit_resume_summary.json')['generated']==1

def test_report_does_not_label_lpips_only_as_complete(tmp_path,monkeypatch):
    import csv
    import test_resume_existing as original_test
    original_report=original_test.report
    def partial_report(args):
        extra=tmp_path/'partial_metrics'
        for _,e in collect_records(args.roots,'edits'):
            if e['role']=='protected':
                write(extra/'metrics'/f"{e['id']}.json",{'id':e['id'],'status':'partial','stage':'disruption','protection_id':e['protection_id'],'edit_id':e['id'],'spec':{'test':e['id']},'values':{'LPIPS':.25},'errors':{'DSS':'failed'}})
        args.roots=list(args.roots)+[extra]
        original_report(args)
        rows=list(csv.DictReader((args.out/'summary.csv').open()))
        assert all(r['complete_disruption_pairs']=='False' for r in rows)
        per=list(csv.DictReader((args.out/'per_image.csv').open()))
        assert all(r['has_disruption']=='False' for r in per)
    monkeypatch.setattr(original_test,'report',partial_report)
    original_test.test_resume_partial_legacy_run_preserves_completed(tmp_path,monkeypatch)
