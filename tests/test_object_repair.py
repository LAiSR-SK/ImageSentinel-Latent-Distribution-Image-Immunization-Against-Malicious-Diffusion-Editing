import importlib.util,sys,json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from PIL import Image
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from reviewlab.common import write,sha,digest,collect_records
spec=importlib.util.spec_from_file_location('fix',str(CODE/'repair_object_coverage.py'));fix=importlib.util.module_from_spec(spec);spec.loader.exec_module(fix)

def setup(tmp_path):
    images=[]; entries=[]
    for cat,n in [('human',1),('animal',1),('object',15)]:
        for i in range(n):
            name=f'{cat}{i}.png'; original=tmp_path/'original'/cat/name;original.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(64,64),(80+i,90,100)).save(original)
            dest=tmp_path/'prepared_study/clean'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(original.read_bytes())
            images.append(dict(id=cat+str(i),category=cat,original_name=name,original_sha256=sha(original),clean='clean/'+name,clean_sha256=sha(dest),prompt='Turn red'))
    write(tmp_path/'prepared_study/manifest.json',dict(schema=1,images=images))
    csvrows=[]
    for m in ['hmin','hmax']:
        for source in ['ip2p','flux']:
            for eps in [8,16]:
                folder=tmp_path/'protections'/m/source/str(eps)
                entries.append(dict(method=m,source_model=source,epsilon=eps,folder=str(folder),pattern='{category}/{name}',mask='no_mask',categories=['human','animal']))
                for obj in images:
                    path=folder/obj['category']/obj['original_name'];path.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(64,64),(81+int(obj['id'].removeprefix(obj['category'])),90,100)).save(path)
                    if obj['category']!='object':csvrows.append(dict(image_id=obj['id'],method=m,source_model=source,protected_path=str(path),clean_path=str(tmp_path/'prepared_study'/obj['clean']),mask='no_mask',settings_json=json.dumps(dict(pixel_epsilon_255=eps,supported_categories=['human','animal']))))
    write(tmp_path/'configs/existing_folders.json',dict(clean_root=str(tmp_path/'original'),sets=entries))
    import csv
    table=tmp_path/'prior.csv'
    with table.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
    fix.import_images(NS(manifest=tmp_path/'prepared_study/manifest.json',csv=table,out=tmp_path/'runs/existing'))
    return NS(config='configs/existing_folders.json',manifest='prepared_study/manifest.json',out='runs/existing',apply=False,sync_only=False)

def test_repair_and_resume(tmp_path,monkeypatch):
    a=setup(tmp_path);monkeypatch.chdir(tmp_path)
    import reviewlab.edit as ed
    monkeypatch.setattr(ed,'load_editor',lambda *args: NS(__call__=None))
    class Echo:
        def __call__(self,**kw):return NS(images=[kw['image']])
    monkeypatch.setattr(ed,'load_editor',lambda *a:Echo())
    editargs=NS(roots=['runs/existing'],out='runs/comparison/flux',target='flux',precision='bf16',revision=None,steps=2,guidance=3.5,image_guidance=1.5,seeds=[0],device='cpu',limit=None,dry_run=False)
    ed.edit(editargs)
    edits={p:p.read_bytes() for p in (tmp_path/'runs/comparison/flux').rglob('*') if p.is_file() and p.name!='edit_resume_summary.json'}
    before={p:p.read_bytes() for p in (tmp_path/'runs/existing').rglob('*') if p.is_file()}
    fix.repair(a);assert all(p.read_bytes()==b for p,b in before.items())
    a.apply=True;fix.repair(a)
    allr=collect_records(['runs/existing'],'protected');assert len(allr)==136
    assert all(r['config']['supported_categories']==fix.CATS for _,r in allr)
    assert all(p.read_bytes()==b for p,b in edits.items())
    configs={}
    for _,r in allr:configs.setdefault(fix.key(r),set()).add(digest(r['config']))
    assert all(len(s)==1 for s in configs.values())
    ed.edit(editargs);assert all(p.read_bytes()==b for p,b in edits.items())
    summary=json.loads((tmp_path/'runs/comparison/flux/edit_resume_summary.json').read_text());assert summary['generated']==134 and summary['skipped_completed']==17
    state={p:p.read_bytes() for p in (tmp_path/'runs/existing').rglob('*') if p.is_file()}
    fix.repair(a);assert all(p.read_bytes()==b for p,b in state.items())

def test_missing_selected_file_stops_before_mutation(tmp_path,monkeypatch):
    a=setup(tmp_path);a.apply=True;monkeypatch.chdir(tmp_path)
    (tmp_path/'protections/hmax/flux/16/object/object14.png').unlink()
    before={p:p.read_bytes() for p in (tmp_path/'runs/existing').rglob('*') if p.is_file()}
    with pytest.raises(FileNotFoundError):fix.repair(a)
    assert all(p.read_bytes()==b for p,b in before.items())
    assert len(list((tmp_path/'runs/existing/protected').rglob('*.json')))==16


def test_wrong_epsilon_stops_before_mutation(tmp_path,monkeypatch):
    a=setup(tmp_path);a.apply=True;monkeypatch.chdir(tmp_path)
    Image.new('RGB',(64,64),(250,250,250)).save(tmp_path/'protections/hmax/flux/16/object/object14.png')
    before={p:p.read_bytes() for p in (tmp_path/'runs/existing').rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='budget'):fix.repair(a)
    assert all(p.read_bytes()==b for p,b in before.items())

def test_audit_reports_all_bad_files_and_exact_budget(tmp_path):
    import csv
    clean=tmp_path/'clean.png';Image.new('RGB',(64,64),(100,100,100)).save(clean)
    rows=[]
    for name,eps,value in [('exact8',8,108),('bad8',8,109),('exact16',16,116),('bad16',16,117)]:
        path=tmp_path/(name+'.png');Image.new('RGB',(64,64),(value,100,100)).save(path)
        rows.append(dict(method='hmin',source_model='flux',image_id=name,protected_path=str(path),clean_path=str(clean),settings_json=json.dumps({'pixel_epsilon_255':eps})))
    output=tmp_path/'audit.csv'
    with pytest.raises(ValueError,match='2 object inputs'):fix.audit_object_budgets(rows,output)
    data=list(csv.DictReader(output.open()))
    assert [r['status'] for r in data]==['ok','over_budget','ok','over_budget']
    assert [r['max_difference_255'] for r in data]==['8','9','16','17']
    assert all(r['protected_format']=='PNG' for r in data)
    assert all(Path(r['protected_path']).exists() for r in data)
