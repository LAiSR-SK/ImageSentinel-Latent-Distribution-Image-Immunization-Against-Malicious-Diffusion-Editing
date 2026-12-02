"""Prepare a shared cohort and import CSV from explicitly labeled folder sets."""
from pathlib import Path
import csv,json,math,random
import numpy as np
from PIL import Image
from .common import read,write,sha,digest,save_pil,csv_write,normalize_source

METHODS={'hmin':'hmin','hmax':'hmax','diffprotect':'Diff-Protect','difprotect':'Diff-Protect','diffusionguard':'DiffusionGuard','diffvax':'DiffVax'}

def prepare_folders(args):
    config_path=Path(args.config).resolve();cfg=read(config_path);base=config_path.parent
    out=Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new empty output folder')
    def resolve(v):return (base/str(v)).resolve()
    clean_root=resolve(cfg['clean_root']);prompt_root=resolve(cfg['prompt_root'])
    sets=[];seen=set()
    for entry in cfg['sets']:
        e=dict(entry);key=''.join(c for c in e['method'].lower() if c.isalnum())
        if key not in METHODS:raise ValueError('Existing folders support Hmin, Hmax, Diff-Protect, DiffusionGuard and DiffVax; generate PCA/EditShield separately')
        e['method']=METHODS[key]
        e['source_model']=normalize_source(e.get('source_model','model_agnostic' if e['method']=='DiffVax' else 'unknown'))
        if e['method']=='DiffVax' and e['source_model']!='model_agnostic':raise ValueError('Use one model_agnostic DiffVax set per budget/configuration')
        e['categories']=e.get('categories',['human','animal','object'])
        if not isinstance(e['categories'],list) or not e['categories'] or len(set(e['categories']))!=len(e['categories']) or not set(e['categories'])<= {'human','animal','object'}:
            raise ValueError('categories must be a nonempty unique list of human, animal, object')
        eps=e.get('epsilon')
        if eps is not None and (type(eps) not in (int,float) or not math.isfinite(eps) or not 0<eps<=255):raise ValueError('epsilon must be a pixel budget in (0,255], or null')
        if e.get('mask','no_mask') not in ('mask','no_mask'):raise ValueError('mask must be mask or no_mask')
        e['folder']=resolve(e['folder'])
        if not e['folder'].is_dir():raise ValueError(f'Missing folder: {e["folder"]}')
        e['pattern']=e.get('pattern','{category}/{name}')
        if '{name}' not in e['pattern'] and '{stem}' not in e['pattern']:raise ValueError('pattern must contain {name} or {stem}')
        identity=(e['method'],e['source_model'],eps,e.get('mask','no_mask'),json.dumps(e.get('settings',{}),sort_keys=True))
        if identity in seen:raise ValueError('Duplicate method/model/budget configuration; DiffVax needs only one set for both editors')
        seen.add(identity);sets.append(e)
    if not sets:raise ValueError('Provide at least one existing folder set')
    counts=dict(zip(['human','animal','object'],args.counts))
    if any(type(n)!=int or n<1 for n in counts.values()):raise ValueError('Counts must be positive integers')
    eligible={c:[] for c in counts};audit=[];paired_paths={};ambiguous=[];file_owners={}
    for cat in counts:
        mapping={}
        with (prompt_root/f'run_log_{cat}.csv').open(newline='',encoding='utf-8-sig') as f:
            for r in csv.reader(f):
                if not r or r[0].lower() in ('image','filename'):continue
                if len(r)!=2 or r[0] in mapping:raise ValueError('Prompt CSV requires unique filename,prompt rows')
                if Path(r[0]).name!=r[0]:raise ValueError('Prompt filenames must be basenames')
                mapping[r[0]]=r[1]
        for name,prompt in sorted(mapping.items()):
            clean=clean_root/cat/name;paths=[];problems=[]
            try:
                with Image.open(clean) as im:x=np.array(im.convert('RGB'),dtype=np.int16)
                if min(x.shape[:2])<64 or any(v%16 for v in x.shape[:2]):raise ValueError('Clean dimensions must be >=64 and divisible by16 for the shared FLUX/IP2P study; no automatic resizing')
            except Exception as ex:
                audit.append(dict(category=cat,name=name,status='excluded',reason=str(ex)));continue
            for set_index,e in enumerate(sets):
                if cat not in e['categories']:continue
                try:
                    rel=e['pattern'].format(category=cat,name=name,stem=Path(name).stem)
                    p=(e['folder']/rel).resolve()
                    if not p.is_relative_to(e['folder']):raise ValueError('Pattern escapes configured folder')
                    owner=file_owners.setdefault(str(p),set_index)
                    if owner!=set_index:ambiguous.append(f'{p} is assigned to multiple method/model/budget sets')
                    pair_key=(set_index,str(p))
                    previous=paired_paths.setdefault(pair_key,(cat,name))
                    if previous!=(cat,name):ambiguous.append(f'{p} maps to both {previous} and {(cat,name)}')
                    with Image.open(p) as im:y=np.array(im.convert('RGB'),dtype=np.int16)
                    if x.shape!=y.shape:raise ValueError('Clean/protected dimensions differ')
                    actual=int(np.abs(x-y).max())
                    if e.get('epsilon') is not None and actual>e['epsilon']:raise ValueError(f'Pixel difference {actual} exceeds epsilon {e["epsilon"]}; check pairing/budget')
                    paths.append((set_index,p))
                except Exception as ex:problems.append(f'{e["method"]}/{e["source_model"]}/epsilon={e.get("epsilon")}: {ex}')
            audit.append(dict(category=cat,name=name,status='excluded' if problems else 'eligible',reason='; '.join(problems)))
            if not problems:eligible[cat].append((name,prompt,clean,paths))
    out.mkdir(parents=True,exist_ok=True);csv_write(out/'folder_audit.csv',audit)
    csv_write(out/'category_applicability.csv',[dict(method=e['method'],source_model=e['source_model'],epsilon=e.get('epsilon'),mask=e.get('mask','no_mask'),category=c,status='applicable' if c in e['categories'] else 'not applicable') for e in sets for c in counts])
    if ambiguous:
        write(out/'preparation_status.json',dict(complete=False,ambiguous=ambiguous))
        raise ValueError('Ambiguous protected-file reuse across originals or method/condition sets; check folders and patterns. See preparation_status.json')
    available={c:len(v) for c,v in eligible.items()}
    write(out/'preparation_status.json',dict(requested=counts,available=available,complete=False))
    if any(available[c]<counts[c] for c in counts):raise ValueError(f'Insufficient common pairs: {available}; requested {counts}. See folder_audit.csv; no study manifest/CSV created')
    rng=random.Random(args.seed);images=[];imports=[]
    for cat in counts:
        for name,prompt,clean,paths in sorted(rng.sample(eligible[cat],counts[cat])):
            ident=cat+'_'+digest({'name':name,'bytes':sha(clean)})[:16]
            rel=f'clean/{ident}.png';save_pil(Image.open(clean),out/rel)
            images.append(dict(id=ident,category=cat,original_name=name,original_sha256=sha(clean),clean=rel,clean_sha256=sha(out/rel),prompt=prompt))
            for set_index,p in paths:
                e=sets[set_index]
                settings=dict(e.get('settings',{}));settings['pixel_epsilon_255']=e.get('epsilon');settings['supported_categories']=e['categories']
                imports.append(dict(image_id=ident,method=e['method'],source_model=e['source_model'],protected_path=str(p),clean_path=str((out/rel).resolve()),mask=e.get('mask','no_mask'),settings_json=json.dumps(settings,sort_keys=True)))
    write(out/'manifest.json',dict(schema=1,category_counts=counts,selection_seed=args.seed,preprocessing='RGB conversion only; no crop/resize',images=images))
    csv_write(out/'import.csv',imports,fields=['image_id','method','source_model','protected_path','clean_path','mask','settings_json'])
    write(out/'preparation_status.json',dict(requested=counts,available=available,complete=True,images=len(images),import_rows=len(imports)))
    print(f'Prepared {len(images)} originals and {len(imports)} import rows in {out}. No PCA/EditShield generated. Verify historical clean pairing before import.')
