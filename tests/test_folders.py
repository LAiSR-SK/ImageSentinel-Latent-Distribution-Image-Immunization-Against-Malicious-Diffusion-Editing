import csv,json
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from reviewlab.folders import prepare_folders
from reviewlab.common import read,write,collect_records,edit_experiment
from reviewlab.generate import import_images

@pytest.fixture
def setup(tmp_path):
    for cat in ['human','animal','object']:
        d=tmp_path/'clean'/cat;d.mkdir(parents=True)
        for i in range(2):Image.fromarray(np.full((64,64,3),100+i,dtype=np.uint8)).save(d/f'{i}.png')
        (tmp_path/'prompts').mkdir(exist_ok=True)
        (tmp_path/'prompts'/f'run_log_{cat}.csv').write_text('filename,prompt\n0.png,Turn red\n1.png,Turn blue\n')
    sets=[]
    for method in ['Hmin','Hmax','Dif-protect','DiffusionGuard','Diffvax']:
        for eps in [8,16]:
            folder=tmp_path/f'{method}_{eps}'
            for cat in ['human','animal','object']:
                (folder/cat).mkdir(parents=True)
                for i in range(2):Image.fromarray(np.full((64,64,3),100+i+eps,dtype=np.uint8)).save(folder/cat/f'{i}.png')
            sets.append(dict(method=method,source_model='model_agnostic' if method=='Diffvax' else 'ip2p',epsilon=eps,folder=str(folder)))
    config=tmp_path/'folders.json';write(config,dict(clean_root='clean',prompt_root='prompts',sets=sets))
    return NS(config=config,out=tmp_path/'prepared',counts=[1,1,1],seed=42)

def test_folder_end_to_end(setup,tmp_path):
    prepare_folders(setup)
    rows=list(csv.DictReader((setup.out/'import.csv').open()));assert len(rows)==30
    assert {r['method'] for r in rows}=={'hmin','hmax','Diff-Protect','DiffusionGuard','DiffVax'}
    assert len([r for r in rows if r['method']=='DiffVax'])==6
    assert all(r['source_model']=='model_agnostic' for r in rows if r['method']=='DiffVax')
    import_images(NS(manifest=setup.out/'manifest.json',csv=setup.out/'import.csv',out=tmp_path/'imported'))
    records=collect_records([tmp_path/'imported'],'protected');assert len(records)==30
    manifest=read(setup.out/'manifest.json'); hashes={r['id']:r['clean_sha256'] for r in manifest['images']}
    assert all(r['clean_sha256']==hashes[r['image_id']] for _,r in records)
    for target in ['ip2p','flux']:assert edit_experiment('model_agnostic',target)=='model_agnostic_evaluation'
    with pytest.raises(FileExistsError):prepare_folders(setup)

def test_missing_pair_is_excluded_before_selection(setup):
    cfg=read(setup.config);Path(cfg['sets'][0]['folder'],'human','0.png').unlink()
    prepare_folders(setup)
    assert next(r for r in read(setup.out/'manifest.json')['images'] if r['category']=='human')['original_name']=='1.png'
    assert 'excluded' in (setup.out/'folder_audit.csv').read_text()

def test_budget_mismatch_stops_short_cohort(setup):
    cfg=read(setup.config);cfg['sets'][0]['epsilon']=1;write(setup.config,cfg)
    with pytest.raises(ValueError,match='Insufficient common pairs'):prepare_folders(setup)
    assert not (setup.out/'import.csv').exists()
    assert not read(setup.out/'preparation_status.json')['complete']

@pytest.mark.parametrize('method',['pca_minus','EditShield'])
def test_new_methods_not_imported_by_scanner(setup,method):
    cfg=read(setup.config);cfg['sets'][0]['method']=method;write(setup.config,cfg)
    with pytest.raises(ValueError,match='generate PCA/EditShield'):prepare_folders(setup)

def test_pattern_and_duplicate_diffvax(setup):
    cfg=read(setup.config);cfg['sets'].append(cfg['sets'][-1]);write(setup.config,cfg)
    with pytest.raises(ValueError,match='Duplicate'):prepare_folders(setup)

def test_custom_filename_pattern(setup):
    cfg=read(setup.config);e=cfg['sets'][0]
    for p in Path(e['folder']).rglob('*.png'):p.rename(p.with_name('protected_'+p.name))
    e['pattern']='{category}/protected_{stem}.png';write(setup.config,cfg)
    prepare_folders(setup);assert read(setup.out/'preparation_status.json')['complete']

def test_flat_ambiguous_pairing_rejected(setup):
    cfg=read(setup.config);e=cfg['sets'][0]
    for p in (Path(e['folder'])/'human').glob('*.png'):
        (Path(e['folder'])/p.name).write_bytes(p.read_bytes())
    e['pattern']='{name}';write(setup.config,cfg)
    with pytest.raises(ValueError,match='Ambiguous'):prepare_folders(setup)
    assert not (setup.out/'manifest.json').exists()

def test_same_folder_assigned_to_hmin_hmax_rejected(setup):
    cfg=read(setup.config);cfg['sets'][2]['folder']=cfg['sets'][0]['folder'];write(setup.config,cfg)
    with pytest.raises(ValueError,match='Ambiguous'):prepare_folders(setup)
    assert not (setup.out/'import.csv').exists()

def test_human_only_diffusionguard_keeps_other_categories(setup,tmp_path):
    import shutil
    from reviewlab.report import report
    cfg=read(setup.config)
    for e in cfg['sets']:
        if e['method']=='DiffusionGuard':
            e['categories']=['human'];e['mask']='mask'
            for c in ['animal','object']:shutil.rmtree(Path(e['folder'])/c)
    write(setup.config,cfg);prepare_folders(setup)
    rows=list(csv.DictReader((setup.out/'import.csv').open()))
    assert len(rows)==26
    dg=[r for r in rows if r['method']=='DiffusionGuard'];assert len(dg)==2
    assert all(r['image_id'].startswith('human_') and r['mask']=='mask' for r in dg)
    assert len(read(setup.out/'manifest.json')['images'])==3
    assert 'not applicable' in (setup.out/'category_applicability.csv').read_text()
    dest=tmp_path/'imported';import_images(NS(manifest=setup.out/'manifest.json',csv=setup.out/'import.csv',out=dest))
    report(NS(roots=[dest],out=tmp_path/'report',gallery_limit=0))
    coverage=list(csv.DictReader((tmp_path/'report/category_coverage.csv').open()))
    na=[r for r in coverage if r['method']=='DiffusionGuard' and r['category']!='human']
    assert len(na)==4 and all(r['status']=='not applicable (declared)' for r in na)
    assert all(r['n_images']=='1' for r in coverage if r['method']=='DiffVax')

@pytest.mark.parametrize('categories',[[],['human','human'],['animals']])
def test_invalid_category_scope_rejected(setup,categories):
    cfg=read(setup.config);cfg['sets'][0]['categories']=categories;write(setup.config,cfg)
    with pytest.raises(ValueError,match='categories must'):prepare_folders(setup)

def test_diffvax_single_unconstrained_set(setup,tmp_path):
    from reviewlab.common import ROOT
    template=read(ROOT/'configs/existing_folders.json')
    entries=[e for e in template['sets'] if e['method']=='DiffVax']
    assert len(entries)==1 and entries[0]['epsilon'] is None
    assert entries[0]['source_model']=='model_agnostic'
    cfg=read(setup.config);dv=next(e for e in cfg['sets'] if e['method']=='Diffvax');dv['epsilon']=None
    cfg['sets']=[e for e in cfg['sets'] if e['method']!='Diffvax']+[dv];write(setup.config,cfg)
    prepare_folders(setup)
    rows=list(csv.DictReader((setup.out/'import.csv').open()))
    dvrows=[r for r in rows if r['method']=='DiffVax'];assert len(dvrows)==3
    assert all(json.loads(r['settings_json'])['pixel_epsilon_255'] is None for r in dvrows)
    import_images(NS(manifest=setup.out/'manifest.json',csv=setup.out/'import.csv',out=tmp_path/'imported'))
    protections=[p for _,p in collect_records([tmp_path/'imported'],'protected') if p['method']=='DiffVax']
    assert len(protections)==3 and all(p['epsilon'] is None and 'epsilon_not_declared' in p['image'] for p in protections)
