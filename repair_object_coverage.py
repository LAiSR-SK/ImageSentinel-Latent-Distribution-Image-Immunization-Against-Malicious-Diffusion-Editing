#!/usr/bin/env python3
"""Add existing Hmin/Hmax object protections without reselecting the cohort.
Run from the project directory; this file stays OUTSIDE reviewlab to preserve code IDs.
"""
import argparse, copy, csv, json, shutil, sys, tempfile, uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path.cwd()))
from reviewlab.common import read,write,sha,digest,load_manifest,valid_record,normalize_source
from reviewlab.generate import import_images

CATS=['human','animal','object']

def key(r):return (r['method'],r.get('source',r.get('source_model')),r.get('epsilon'),r.get('mask','no_mask'))

def audit_object_budgets(rows, destination, allow_budget_mismatch=False):
    """Measure the exact RGB pixel differences used by the PNG import check."""
    import numpy as np
    from PIL import Image
    from collections import Counter
    result=[]
    for row in rows:
        eps=json.loads(row['settings_json'])['pixel_epsilon_255']
        item={k:row[k] for k in ('method','source_model','image_id','protected_path','clean_path')}
        item.update(epsilon_255=eps,status='ok',error='',max_difference_255='',mean_difference_255='',p99_difference_255='',channels_over_budget_percent='',protected_format='',clean_format='',protected_size='',clean_size='')
        try:
            with Image.open(row['protected_path']) as im:
                item['protected_format']=im.format;item['protected_size']=str(im.size)
                protected=np.array(im.convert('RGB'),dtype=np.int16)
            with Image.open(row['clean_path']) as im:
                item['clean_format']=im.format;item['clean_size']=str(im.size)
                clean=np.array(im.convert('RGB'),dtype=np.int16)
            if protected.shape!=clean.shape:
                item.update(status='dimension_mismatch',error='Different dimensions; no resizing applied')
            else:
                diff=np.abs(protected-clean)
                maximum=int(diff.max())
                item.update(max_difference_255=maximum,mean_difference_255=float(diff.mean()),
                    p99_difference_255=float(np.percentile(diff,99)),channels_over_budget_percent=float((diff>eps).mean()*100))
                if maximum/255>eps/255+1e-6:
                    item.update(status='over_budget',error='Saved RGB pixels exceed declared epsilon against the frozen clean reference')
        except Exception as ex:item.update(status='read_error',error=str(ex))
        result.append(item)
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    bad=[r for r in result if r['status']!='ok']
    print(f'Object budget audit: {len(result)} checked; {len(bad)} need attention. CSV: {destination.resolve()}',flush=True)
    for condition,count in sorted(Counter((r['method'],r['source_model'],r['epsilon_255'],r['status']) for r in result).items()):
        print('  ',condition,':',count,flush=True)
    for r in bad:
        print(f"CHECK {r['method']} {r['source_model']} epsilon={r['epsilon_255']} image={r['image_id']} status={r['status']} max_pixel_difference={r['max_difference_255']} format={r['protected_format']}\n  protected: {r['protected_path']}\n  clean: {r['clean_path']}",flush=True)
    blocking=[r for r in bad if r['status']!='over_budget' or not allow_budget_mismatch]
    if bad and not blocking:print('WARNING: accepting declared-budget mismatches explicitly; all images retained unchanged',flush=True)
    if blocking:
        raise ValueError(f'{len(bad)} object inputs failed budget/dimension checks. See {destination}. No existing results were changed; do not relabel epsilon or clip images automatically.')
    return result

def require_complete_objects(out, manifest_path):
    """Do not relabel coverage until all eight copied object sets are present."""
    manifest,base=load_manifest(manifest_path)
    objects={r['id']:r for r in manifest['images'] if r['category']=='object'}
    if len(objects)!=15:raise ValueError('Expected the existing 15 selected objects')
    expected={(m,s,e,'no_mask') for m in ('hmin','hmax') for s in ('ip2p','flux') for e in (8,16)}
    seen={};configs={}
    for path in (out/'protected').rglob('*.json'):
        r=read(path)
        if r.get('status')!='ok' or r.get('method') not in ('hmin','hmax'):continue
        if r.get('removal') or key(r) not in expected:continue
        c=copy.deepcopy(r.get('config',{}));c['supported_categories']=CATS
        configs.setdefault(key(r),set()).add(digest(c))
        if r.get('category')!='object':continue
        k=(key(r),r['image_id'])
        if r['image_id'] not in objects:raise ValueError('Unexpected object outside frozen cohort: '+str(path))
        if k in seen and seen[k]!=r:raise ValueError('Duplicate object condition: '+str(k))
        if not valid_record(path,out):raise ValueError('Object assets missing/corrupt: '+str(path))
        if r['clean_sha256']!=objects[r['image_id']]['clean_sha256']:raise ValueError('Object clean reference mismatch: '+str(path))
        seen[k]=r
    missing=[(k,i) for k in expected for i in objects if (k,i) not in seen]
    if missing:raise ValueError(f'{len(missing)} object protections missing. Copy the complete repaired runs/existing folder before --sync-only. No metadata changed.')
    if any(len(v)!=1 for v in configs.values()):raise ValueError('Mixed protection configurations; refusing to merge metadata')
    print('Verified copied objects: all 120 records and assets present',flush=True)


def repair(args):
    project=Path.cwd().resolve(); out=Path(args.out).resolve()
    audit=project/'repair_backups'/('objects_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
    changes=[]
    def replace(path,new):
        if read(path)==new:return
        # Backups sit outside all result roots so record collectors never read them.
        rel=path.resolve().relative_to(project)
        backup=audit/'before'/rel;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,backup)
        changes.append(str(rel));write(path,new)
    if not args.sync_only:
        cp=Path(args.config).resolve();cfg=read(cp);manifest,base=load_manifest(args.manifest)
        objects=[r for r in manifest['images'] if r['category']=='object']
        if len(objects)!=15:raise ValueError('Expected the existing 15 selected objects; refusing to reselect or guess')
        entries=[e for e in cfg['sets'] if e['method'].lower() in ('hmin','hmax')]
        expected={(m,s,e,'no_mask') for m in ('hmin','hmax') for s in ('ip2p','flux') for e in (8,16)}
        for e in entries:e['method']=e['method'].lower();e['source_model']=normalize_source(e['source_model'])
        if len(entries)!=8 or {key(e) for e in entries}!=expected:raise ValueError('Expected exactly eight unmasked Hmin/Hmax source/budget sets')
        existing=[(p,read(p)) for p in (out/'protected').rglob('*.json')]
        rows=[]; owners={}
        replacements={}
        if getattr(args,'png_recovery',None):
            from regenerate_object_png import resolved_replacements
            replacements=resolved_replacements(args.png_recovery,args.manifest)
            if getattr(args,'allow_budget_mismatch',False):raise ValueError('PNG recovery always enforces strict budgets')
        provenance={}
        for e in entries:
            matches=[(p,r) for p,r in existing if r.get('status')=='ok' and key(r)==key(e)]
            if not matches:raise ValueError('No prior imported records for '+str(key(e)))
            settings=[]
            for p,r in matches:
                if not r.get('imported') or not valid_record(p,out):raise ValueError('Invalid existing imported protection: '+str(p))
                c=copy.deepcopy(r['config']);c['supported_categories']=CATS
                settings.append(c)
            if len({digest(c) for c in settings})!=1:raise ValueError('Multiple prior configurations for '+str(key(e)))
            config=settings[0]
            if config.get('pixel_epsilon_255')!=e['epsilon']:raise ValueError('Existing settings disagree with configured epsilon: '+str(key(e)))
            for obj in objects:
                name=obj['original_name'];clean=base/obj['clean']
                original=(cp.parent/cfg['clean_root']/'object'/name).resolve()
                if sha(original)!=obj['original_sha256']:raise ValueError('Original object differs from frozen manifest: '+name)
                path=(cp.parent/e['folder']/e.get('pattern','{category}/{name}').format(category='object',name=name,stem=Path(name).stem)).resolve()
                replacement=replacements.get((obj['id'],e['method'],e['source_model'],e['epsilon']))
                if replacement:
                    path,details=replacement
                    provenance[(key(e),obj['id'])]=details
                if not path.is_file():raise FileNotFoundError('Missing selected protection: '+str(path))
                owner=(key(e),obj['id'])
                if path in owners and owners[path]!=owner:raise ValueError('One file assigned to different conditions: '+str(path))
                owners[path]=owner
                rows.append(dict(image_id=obj['id'],method=e['method'],source_model=e['source_model'],protected_path=str(path),clean_path=str(clean),mask=e.get('mask','no_mask'),settings_json=json.dumps(config)))
        audit_object_budgets(rows,project/'object_budget_audit.csv',getattr(args,'allow_budget_mismatch',False))
        # Stage all imports first. The existing importer validates dimensions and
        # epsilon against the frozen clean images before ANY result root is changed.
        with tempfile.TemporaryDirectory(prefix='object_repair_') as td:
            stage=Path(td)/'stage'; table=Path(td)/'objects.csv'
            with table.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            import_images(NS(manifest=str(Path(args.manifest).resolve()),csv=str(table),out=str(stage),allow_budget_mismatch=getattr(args,'allow_budget_mismatch',False)))
            staged=list((stage/'protected').rglob('*.json'))
            if len(staged)!=120:raise ValueError('Expected exactly 120 object protection records')
            for p in staged:
                r=read(p);details=provenance.get((key(r),r['image_id']))
                if details:
                    r['png_regeneration']=details;write(p,r)
            known={(key(r),r['image_id']):r for _,r in existing if r.get('status')=='ok'}
            for p in staged:
                r=read(p); prior=known.get((key(r),r['image_id']))
                if prior and prior['id']!=r['id']:raise ValueError('Object already imported under another identity; refusing duplicate: '+r['image_id'])
                if prior and prior.get('png_regeneration') and r.get('png_regeneration'):
                    old_generation=prior['png_regeneration']['generated_record'];new_generation=r['png_regeneration']['generated_record']
                    if old_generation['spec']!=new_generation['spec'] or old_generation['image_sha256']!=new_generation['image_sha256']:
                        raise ValueError('Regenerated scientific identity changed: '+r['image_id'])
                    # A byte-identical retry can have different elapsed time; preserve first import provenance.
                    r['png_regeneration']=prior['png_regeneration'];write(p,r)
            files=[p for p in stage.rglob('*') if p.is_file()]
            for p in files:
                dest=out/p.relative_to(stage)
                if dest.exists() and sha(dest)!=sha(p):raise ValueError('Destination conflict: '+str(dest))
            print('Preflight passed: 15 frozen objects x 8 conditions = 120 protections',flush=True)
            if not args.apply:
                print('CHECK ONLY. No existing files changed. Run again with --apply.');return
            for p in files:
                dest=out/p.relative_to(stage)
                if not dest.exists():
                    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
            for e in cfg['sets']:
                if e['method'].lower() in ('hmin','hmax'):e['categories']=CATS
            replace(cp,cfg)
            audit.mkdir(parents=True,exist_ok=True);shutil.copy2(table,audit/'added_objects.csv')
    elif not args.apply:raise ValueError('--sync-only requires --apply')
    else:require_complete_objects(out,args.manifest)
    # Correct category/reporting metadata in originals and already-created removal
    # records. Preserve immutable import specs, IDs, asset hashes and editing records.
    roots=project/'runs'; corrected={}
    # Restrict metadata updates to the repaired unmasked baseline configurations.
    allowed=set()
    for path in (out/'protected').rglob('*.json'):
        r=read(path)
        if r.get('status')!='ok' or not r.get('imported') or r.get('removal'):continue
        if r.get('method') not in ('hmin','hmax') or r.get('mask')!='no_mask':continue
        if r.get('source') not in ('ip2p','flux') or r.get('epsilon') not in (8,16):continue
        c=copy.deepcopy(r['config']);c['supported_categories']=CATS
        allowed.add((key(r),digest(c)))
    def in_scope(r):
        if r.get('status')!='ok' or r.get('method') not in ('hmin','hmax'):return False
        c=copy.deepcopy(r.get('config',{}))
        while 'protection' in c:c=c['protection']
        if 'supported_categories' not in c:return False
        c['supported_categories']=CATS
        return (key(r),digest(c)) in allowed
    for path in roots.rglob('protected/**/*.json'):
        record=read(path)
        if not in_scope(record):continue
        if record.get('status')!='ok' or record.get('method') not in ('hmin','hmax'):continue
        if record.get('source') not in ('ip2p','flux') or record.get('epsilon') not in (8,16):continue
        c=record.get('config',{})
        while 'protection' in c:c=c['protection']
        if 'supported_categories' in c and set(c['supported_categories']) not in ({'human','animal'},set(CATS)):
            raise ValueError('Unexpected category declaration; no metadata updated: '+str(path))
    for path in roots.rglob('protected/**/*.json'):
        r=read(path)
        if not in_scope(r):continue
        if r.get('status')!='ok' or r.get('method') not in ('hmin','hmax'):continue
        if r.get('source') not in ('ip2p','flux') or r.get('epsilon') not in (8,16):continue
        c=r.get('config',{})
        while 'protection' in c:c=c['protection']
        if 'supported_categories' not in c:continue # generated ablations/baselines untouched
        previous=c['supported_categories']
        if previous!=CATS:
            if set(previous)!= {'human','animal'}:raise ValueError('Unexpected category declaration: '+str(path))
            c['supported_categories']=CATS
            r['category_metadata_correction']={'previous_supported_categories':previous,'supported_categories':CATS,'reason':'Object category mistakenly excluded; original import spec and ID retained for cache continuity'}
            replace(path,r)
        corrected[r['id']]=digest(r['config'])
    # Existing diagnostic outputs store a reporting group fingerprint in their row.
    for path in roots.rglob('diagnostics/**/*.json'):
        r=read(path); row=r.get('row',{});pid=row.get('protection_id')
        if r.get('status')=='ok' and pid in corrected and row.get('config')!=corrected[pid]:
            row['config']=corrected[pid];replace(path,r)
    audit.mkdir(parents=True,exist_ok=True)
    write(audit/'repair_summary.json',dict(metadata_files_updated=changes,objects_added_or_verified=120 if not args.sync_only else None,edits_modified=False))
    print('DONE. Existing image bytes and edit records retained. Backups:',audit)
    print('Refresh affected metrics/reports after resuming edits; rerun removal/diagnostics commands if they previously ran without the objects.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/existing_folders.json');p.add_argument('--manifest',default='prepared_study/manifest.json')
    p.add_argument('--out',default='runs/existing');p.add_argument('--apply',action='store_true');p.add_argument('--sync-only',action='store_true')
    p.add_argument('--allow-budget-mismatch',action='store_true',help='Accept over-budget saved protections, record measured differences; never bypass pairing/dimension/integrity checks')
    p.add_argument('--png-recovery',help='Validated recovery directory produced by regenerate_object_png.py')
    repair(p.parse_args())
