import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from PIL import Image
from test_object_repair import setup
from reviewlab.common import read,write,sha,collect_records
import regenerate_object_png as recovery


def fixture(tmp_path,monkeypatch):
    args=setup(tmp_path);monkeypatch.chdir(tmp_path)
    cfg=read(args.config)
    # Thirteen JPEG-encoded objects per condition, including files named .png:
    # selection must inspect encoding, not just the extension.
    for e in cfg['sets']:
        for i in range(13):
            p=Path(e['folder'])/'object'/f'object{i}.png'
            Image.new('RGB',(64,64),(180,180,180)).save(p,format='JPEG')
    args.recovery='recovery/object_png';args.device='cpu'
    return args


def fake_generation(monkeypatch,calls):
    import reviewlab.generate as generation
    class VAE:
        def encode(self,x):return NS(latent_dist=NS(mean=x,var=torch.ones_like(x)))
    monkeypatch.setattr(generation,'load_vae',lambda *a,**k:VAE())
    def protect(x,vae,c,seed,scheduler):
        calls.append((c['source'],c['method'],c['epsilon'],seed))
        return (x+1/255).clamp(0,1),[1.,.5]
    monkeypatch.setattr(generation,'protect',protect)
    def runner(command,check):
        value=lambda flag:command[command.index(flag)+1]
        generation.generate(NS(manifest=value('--manifest'),out=value('--out'),source=value('--source'),
            device='cpu',suite='baseline',methods='hmin,hmax',epsilon=[8,16],revision=None,
            include_editshield=False,steps=None,limit=None,dry_run=False))
    return runner


def test_recovery_counts_resume_provenance_and_corruption(tmp_path,monkeypatch):
    a=fixture(tmp_path,monkeypatch);calls=[];runner=fake_generation(monkeypatch,calls)
    originals={p:sha(p) for p in (tmp_path/'protections').rglob('*.png')}
    retained={p:sha(p) for p in (tmp_path/'runs/existing/assets').rglob('*.png')}
    recovery.run(a,runner);assert not calls # plan only
    a.apply=True;recovery.run(a,runner)
    assert len(calls)==104
    rs=collect_records(['runs/existing'],'protected')
    assert len(rs)==136 # synthetic 2 existing nonobjects + 15 objects x 8
    regen=[r for _,r in rs if r.get('png_regeneration')]
    assert len(regen)==104
    assert all(r['category']=='object' and r['max_pixel_change']<=r['epsilon']/255 for r in regen)
    assert all(sha(p)==h for p,h in {**originals,**retained}.items())
    from reviewlab.report import regeneration_fields
    assert all(regeneration_fields(r)['input_origin']=='regenerated_png' for r in regen)
    snapshot={p:sha(p) for p in (tmp_path/'runs/existing').rglob('*') if p.is_file()}
    recovery.run(a,runner);assert len(calls)==104
    assert all(sha(p)==h for p,h in snapshot.items())
    # A damaged generated output is retried; valid completed ones are reused.
    p=next((tmp_path/'recovery/object_png/generated/ip2p/protected').rglob('*.json'))
    r=read(p);(tmp_path/'recovery/object_png/generated/ip2p'/r['image']).write_bytes(b'broken')
    recovery.run(a,runner);assert len(calls)==105
    assert all(sha(p)==h for p,h in snapshot.items())
    assert (tmp_path/'recovery/object_png/index.html').exists()
    from reviewlab.report import report
    report(NS(roots=['runs/existing'],out='reports/check',gallery_limit=0,quality_caliper=.01))
    import csv
    provenance=list(csv.DictReader((tmp_path/'reports/check/png_regeneration_provenance.csv').open()))
    assert len(provenance)==104 and all(r['input_origin']=='regenerated_png' for r in provenance)


def test_wrong_clean_and_method_rejected(tmp_path,monkeypatch):
    a=fixture(tmp_path,monkeypatch);calls=[];runner=fake_generation(monkeypatch,calls)
    a.apply=True;recovery.run(a,runner)
    p=next((tmp_path/'recovery/object_png/generated/ip2p/protected').rglob('*.json'));r=read(p)
    broken=dict(r,clean_sha256='wrong');write(p,broken)
    with pytest.raises(ValueError):recovery.resolved_replacements(a.recovery,a.manifest)
    broken=dict(r,method='pca_minus');write(p,broken)
    with pytest.raises(ValueError,match='Unexpected'):recovery.resolved_replacements(a.recovery,a.manifest)


def test_incomplete_recovery_and_different_jpeg_cohorts(tmp_path,monkeypatch):
    a=fixture(tmp_path,monkeypatch);recovery.run(a,lambda *a,**k:None)
    with pytest.raises(ValueError,match='incomplete'):recovery.resolved_replacements(a.recovery,a.manifest)
    p=tmp_path/'protections/hmax/flux/16/object/object12.png';Image.new('RGB',(64,64),(93,90,100)).save(p)
    with pytest.raises(ValueError,match='exactly 13'):recovery.prepare(a)
