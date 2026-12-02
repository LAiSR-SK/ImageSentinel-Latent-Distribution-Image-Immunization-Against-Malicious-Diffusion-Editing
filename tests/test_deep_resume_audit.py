from pathlib import Path
from types import SimpleNamespace as NS
import copy
import pytest
from PIL import Image
from reviewlab.common import read,write,sha,valid_record,copy_verified,collect_records
from test_object_repair import setup,fix


def test_incomplete_success_is_not_cache_hit(tmp_path):
    p=tmp_path/'edits/r.json';write(p,{'status':'ok'})
    assert not valid_record(p,tmp_path)
    image=tmp_path/'x.png';Image.new('RGB',(64,64),'red').save(image)
    write(p,{'status':'ok','image':'x.png','image_sha256':sha(image)})
    assert not valid_record(p,tmp_path) # an edit also needs its clean reference
    cache=tmp_path/'removal_cache/c.json';write(cache,read(p))
    assert valid_record(cache,tmp_path) # image-only preprocessing cache is legitimate


def test_verified_copy_repairs_only_invalid_bytes(tmp_path):
    src=tmp_path/'source.png';Image.new('RGB',(64,64),'red').save(src)
    dest=tmp_path/'cached.png';expected=sha(src)
    copy_verified(src,dest,expected);stamp=dest.stat().st_mtime_ns
    copy_verified(src,dest,expected);assert dest.stat().st_mtime_ns==stamp
    dest.write_bytes(b'broken');copy_verified(src,dest,expected);assert sha(dest)==expected
    src.write_bytes(b'bad source');dest.write_bytes(b'bad destination')
    with pytest.raises(ValueError,match='Source image changed'):copy_verified(src,dest,expected)
    assert dest.read_bytes()==b'bad destination'


def test_corrupt_shared_edit_clean_copy_recovers(tmp_path,monkeypatch):
    setup(tmp_path);monkeypatch.chdir(tmp_path)
    import reviewlab.edit as ed
    class Echo:
        def __call__(self,**kw):return NS(images=[kw['image']])
    monkeypatch.setattr(ed,'load_editor',lambda *a:Echo())
    a=NS(roots=['runs/existing'],out='runs/comparison/ip2p',target='ip2p',precision='fp16',revision=None,
         steps=2,guidance=7.5,image_guidance=1.5,seeds=[0],device='cpu',limit=None,dry_run=False)
    ed.edit(a)
    records=collect_records([a.out],'edits');root,r=records[0];bad=root/r['clean']
    kept={p:p.read_bytes() for p in (root/'edits').rglob('*.json') if read(p)['clean']!=r['clean']}
    bad.write_bytes(b'broken shared clean reference')
    ed.edit(a)
    assert sha(bad)==r['clean_sha256']
    assert len(collect_records([a.out],'edits'))==len(records)
    assert all(p.read_bytes()==b for p,b in kept.items())


def test_repair_does_not_relabel_masked_or_other_quality_configs(tmp_path,monkeypatch):
    a=setup(tmp_path);monkeypatch.chdir(tmp_path)
    base=collect_records([a.out],'protected')[0][1]
    root=tmp_path/'runs/existing'
    # Different mask and quality configuration are intentionally separate studies.
    otherroot=tmp_path/'runs/other_quality'
    import shutil
    shutil.copytree(root/'assets',otherroot/'assets')
    unrelated=[]
    for mode in ('masked','other_quality'):
        r=copy.deepcopy(base);r['id']=mode
        if mode=='masked':r['mask']='mask'
        else:r['config']['quality_control']='separate_configuration'
        p=otherroot/'protected'/f'{mode}.json';write(p,r);unrelated.append((p,p.read_bytes()))
    a.apply=True;fix.repair(a)
    assert all(p.read_bytes()==b for p,b in unrelated)
    assert all(read(p)['config']['supported_categories']==['human','animal'] for p,_ in unrelated)
