#!/usr/bin/env python3
"""Regenerate only the 13 diagnosed JPEG objects using bundled reviewlab methods.
No old images are overwritten. Run from the existing project; --apply starts work.
"""
import argparse
import copy
import csv
import fcntl
import html
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from PIL import Image
from reviewlab.common import read, write, sha, digest, load_manifest, normalize_source, valid_record, runtime, code_identity


def prepare(args):
    cp=Path(args.config).resolve(); cfg=read(cp)
    manifest,base=load_manifest(args.manifest)
    objects=[r for r in manifest['images'] if r['category']=='object']
    if len(objects)!=15:raise ValueError('Expected the frozen 15 objects; do not reselect images')
    entries=[copy.deepcopy(e) for e in cfg['sets'] if e['method'].lower() in ('hmin','hmax')]
    expected={(m,s,e) for m in ('hmin','hmax') for s in ('ip2p','flux') for e in (8,16)}
    for e in entries:e['method']=e['method'].lower();e['source_model']=normalize_source(e['source_model'])
    if len(entries)!=8 or {(e['method'],e['source_model'],e['epsilon']) for e in entries}!=expected:
        raise ValueError('Expected eight Hmin/Hmax conditions at epsilon 8/16')
    selected=set();inputs=[];keep=[]
    import numpy as np
    for e in entries:
        if e.get('mask','no_mask')!='no_mask':raise ValueError('This recovery is for unmasked objects only')
        ids=set()
        for obj in objects:
            name=obj['original_name']; clean=(base/obj['clean']).resolve()
            original=(cp.parent/cfg['clean_root']/'object'/name).resolve()
            if sha(original)!=obj['original_sha256']:raise ValueError('Original changed: '+name)
            p=(cp.parent/e['folder']/e.get('pattern','{category}/{name}').format(category='object',name=name,stem=Path(name).stem)).resolve()
            with Image.open(p) as im:fmt=im.format; a=np.array(im.convert('RGB'),dtype=np.int16)
            with Image.open(clean) as im:b=np.array(im.convert('RGB'),dtype=np.int16)
            if a.shape!=b.shape:raise ValueError('Dimensions differ: '+str(p))
            maximum=int(np.abs(a-b).max())
            info=dict(image_id=obj['id'],method=e['method'],source=e['source_model'],epsilon=e['epsilon'],path=str(p),sha256=sha(p),maximum=maximum,format=fmt)
            inputs.append(info)
            if fmt=='JPEG':ids.add(obj['id'])
            elif fmt=='PNG' and maximum<=e['epsilon']:keep.append(info)
            else:raise ValueError('Unexpected format or over-budget PNG: '+str(p))
        if len(ids)!=13:raise ValueError('Expected exactly 13 JPEG objects in every condition')
        if selected and selected!=ids:raise ValueError('Different JPEG object IDs across conditions')
        selected=ids
    subset=copy.deepcopy(manifest)
    subset['images']=[dict(r,clean=str((base/r['clean']).resolve())) for r in objects if r['id'] in selected]
    return subset,dict(schema=1,manifest_sha256=sha(args.manifest),selected_ids=sorted(selected),original_inputs=inputs,
        kept_png_records=len(keep),expected_regenerated=104,code=code_identity(),runtime=runtime(),
        protocol={'steps':100,'step_size':1/255,'kappa':1.0,'mask':'no_mask','suite':'baseline',
                  'seed':'digest(image_id) first 8 hex digits modulo 2147483647',
                  'note':'Current bundled reviewlab baseline; historical imported optimizer settings are not established by filenames.'})


def resolved_replacements(root, manifest_path):
    """Return validated generated assets and provenance; never infer a method from filenames."""
    root=Path(root).resolve();plan=read(root/'plan.json');m,base=load_manifest(manifest_path)
    if sha(manifest_path)!=plan['manifest_sha256']:raise ValueError('Recovery manifest changed')
    lookup={r['id']:r for r in m['images']}; ids=set(plan['selected_ids'])
    if len(ids)!=13 or any(i not in lookup or lookup[i]['category']!='object' for i in ids):raise ValueError('Invalid recovery cohort')
    expected={(i,method,source,eps) for i in ids for method in ('hmin','hmax') for source in ('ip2p','flux') for eps in (8,16)}
    found={}
    for source in ('ip2p','flux'):
        genroot=root/'generated'/source
        for p in sorted((genroot/'protected').rglob('*.json')):
            r=read(p)
            if r.get('status')!='ok':raise ValueError('Unfinished recovery record: '+str(p))
            k=(r['image_id'],r['method'],r['source'],r['epsilon'])
            if k not in expected or r['source']!=source:raise ValueError('Unexpected recovery method/image/source/budget')
            if k in found:raise ValueError('Duplicate recovery condition; do not mix environments or settings')
            if not valid_record(p,genroot):raise ValueError('Recovery assets missing or corrupt: '+str(p))
            if r['clean_sha256']!=lookup[r['image_id']]['clean_sha256']:raise ValueError('Recovery clean pairing mismatch')
            c=r['config']
            for field in ('steps','step_size','kappa','mask','suite'):
                if c.get(field)!=plan['protocol'][field]:raise ValueError('Recovery protocol mismatch: '+field)
            if c.get('code')!=plan['code'] or r['spec']['runtime']!=plan['runtime']:raise ValueError('Recovery code/runtime differs from plan')
            if c.get('method')!=r['method'] or c.get('source')!=source or c.get('epsilon')!=r['epsilon']:raise ValueError('Recovery configuration identity mismatch')
            if r['mask']!='no_mask':raise ValueError('Unexpected masked recovery')
            asset=genroot/r['image']
            with Image.open(asset) as im:
                if im.format!='PNG':raise ValueError('Recovery must be genuine PNG')
            found[k]=(asset,dict(generated_record=r,generated_record_sha256=sha(p),
                reason='Regenerated JPEG object from exact frozen clean image; saved losslessly as PNG',
                historical_optimizer_equivalence='not established; current reviewlab baseline settings recorded'))
    if set(found)!=expected:raise ValueError(f'Recovery incomplete: {len(expected-set(found))} of 104 protections missing; rerun regenerate_object_png.py --apply')
    return found


def run(args, runner=None):
    root=Path(args.recovery).resolve(); root.mkdir(parents=True,exist_ok=True)
    runner=runner or subprocess.run
    with (root/'.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another recovery process is running')
        subset,plan=prepare(args)
        planpath=root/'plan.json'
        if planpath.exists() and read(planpath)!=plan:raise ValueError('Recovery inputs/code/runtime changed since planning; keep the original environment and inspect before resuming')
        write(planpath,plan);write(root/'manifest.json',subset)
        print('PLAN: 13 objects x Hmin/Hmax x IP2P/FLUX x epsilon 8/16 = 104 new PNG protections; 16 existing PNG protections retained.',flush=True)
        if not args.apply:
            print('CHECK ONLY: no generation or result changes. Run with --apply to execute.',flush=True);return
        for source in ('ip2p','flux'):
            runner([sys.executable,'-m','reviewlab','generate','--manifest',str(root/'manifest.json'),
                '--suite','baseline','--methods','hmin,hmax','--source',source,'--epsilon','8','16',
                '--out',str(root/'generated'/source),'--device',args.device],check=True)
        replacements=resolved_replacements(root,args.manifest)
        from repair_object_coverage import repair
        repair(NS(config=args.config,manifest=args.manifest,out=args.out,apply=True,sync_only=False,
                  allow_budget_mismatch=False,png_recovery=str(root)))
        rows=[]
        for k,(asset,prov) in sorted(replacements.items()):
            rows.append(dict(image_id=k[0],method=k[1],source=k[2],epsilon=k[3],png=str(asset),sha256=sha(asset),
                             generated_id=prov['generated_record']['id']))
        with (root/'regenerated.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        report=root/'index.html'
        report.write_text('<!doctype html><meta charset="utf-8"><title>PNG recovery</title><h1>PNG object recovery complete</h1>'
            '<p>104 protections regenerated; 16 existing PNG protections retained. Strict saved-pixel budgets passed for all 120 object inputs. '
            'Original JPEG files and completed edits were not overwritten. Resume baseline editing and all eight metrics using the complete guide.</p>'
            '<p>Protocol: current bundled Hmin/Hmax baseline, 100 steps, base step size 1/255, kappa=1, epsilon 8/16, unmasked. '
            'Historical imported optimizer equivalence is not established. Combined cohorts include retained and regenerated inputs; provenance is reported.</p>'
            '<a href="regenerated.csv">104 regenerated protections</a><pre>'+html.escape(__import__('json').dumps(plan['protocol'],indent=2))+'</pre>')
        print('COMPLETE: '+str(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/existing_folders.json');p.add_argument('--manifest',default='prepared_study/manifest.json')
    p.add_argument('--out',default='runs/existing');p.add_argument('--recovery',default='recovery/object_png')
    p.add_argument('--device',default='cuda');p.add_argument('--apply',action='store_true')
    a=p.parse_args()
    from reviewlab.phase_log import PhaseLog
    logargs=NS(command='object_png_recovery',out=a.recovery,apply=a.apply)
    with PhaseLog(logargs):run(a)

if __name__=='__main__':main()
