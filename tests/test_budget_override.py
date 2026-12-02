import csv,json
from PIL import Image
import pytest
from test_object_repair import setup,fix
from reviewlab.common import collect_records,sha
from reviewlab.report import budget_fields

def test_override_keeps_pixels_and_reports_real_budget(tmp_path,monkeypatch):
    args=setup(tmp_path);monkeypatch.chdir(tmp_path)
    path=tmp_path/'protections/hmax/flux/16/object/object14.png'
    Image.new('RGB',(64,64),(200,200,200)).save(path);before=sha(path)
    args.apply=True;args.allow_budget_mismatch=True
    fix.repair(args)
    records=collect_records(['runs/existing'],'protected')
    root,r=next((root,r) for root,r in records if r['method']=='hmax' and r['source']=='flux' and r['epsilon']==16 and r['image_id']=='object14')
    assert r['epsilon']==16 and r['budget_mismatch_accepted'] is True
    assert sha(path)==before
    with Image.open(root/r['image']) as im:assert im.getpixel((0,0))==(200,200,200)
    assert budget_fields(r)['within_declared_budget'] is False
    assert budget_fields(r)['measured_protection_max_difference_255']>16
    state={p:p.read_bytes() for p in (tmp_path/'runs/existing').rglob('*') if p.is_file()}
    fix.repair(args);assert all(p.read_bytes()==v for p,v in state.items())

def test_override_still_rejects_wrong_dimensions(tmp_path):
    clean=tmp_path/'clean.png';bad=tmp_path/'bad.png'
    Image.new('RGB',(64,64)).save(clean);Image.new('RGB',(32,32)).save(bad)
    row=dict(method='hmin',source_model='flux',image_id='object',protected_path=str(bad),clean_path=str(clean),settings_json=json.dumps({'pixel_epsilon_255':8}))
    with pytest.raises(ValueError,match='dimension'):fix.audit_object_budgets([row],tmp_path/'audit.csv',True)

def test_removal_budget_refers_to_original_protection():
    p=dict(epsilon=8,max_pixel_change=.8,original_max_pixel_change=8/255,removal={'transform':'jpeg85'})
    assert budget_fields(p)['within_declared_budget'] is True

def test_report_discloses_exceedance(tmp_path,monkeypatch):
    import csv
    import test_resume_existing as original
    from reviewlab.common import read,write
    report=original.report
    def checked(args):
        for root,r in collect_records(args.roots,'protected'):
            path=next(p for p in (root/'protected').rglob('*.json') if read(p)['id']==r['id'])
            r['max_pixel_change']=10/255;write(path,r)
        report(args)
        summary=list(csv.DictReader((args.out/'summary.csv').open()))
        assert all(r['n_images_exceeding_declared_budget']=='1' for r in summary)
        assert 'declared generation budgets' in (args.out/'index.html').read_text()
        audit=list(csv.DictReader((args.out/'budget_audit.csv').open()))
        assert all(r['budget_status']=='exceeds_declared' for r in audit)
    monkeypatch.setattr(original,'report',checked)
    original.test_resume_partial_legacy_run_preserves_completed(tmp_path,monkeypatch)
