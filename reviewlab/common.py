from __future__ import annotations
import csv, hashlib, json, os, platform, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'ip2p':'timbrooks/instruct-pix2pix', 'flux':'black-forest-labs/FLUX.1-Kontext-dev',
          'sd15':'stable-diffusion-v1-5/stable-diffusion-v1-5'}
METRICS = ['DSS','GMSD','HaarPSI','LPIPS','PSNR','SRSIM','VIFp','VSI']

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf-8') as f:
        json.dump(data,f,indent=2,allow_nan=False); temp=f.name
    os.replace(temp,path)

def copy_verified(source, destination, expected_sha256):
    """Keep valid cached bytes; atomically restore missing/corrupt copies from source."""
    import shutil
    source=Path(source);destination=Path(destination)
    if destination.is_file() and sha(destination)==expected_sha256:return
    if sha(source)!=expected_sha256:raise ValueError('Source image changed: '+str(source))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent,delete=False) as f:temp=Path(f.name)
    try:
        shutil.copyfile(source,temp)
        if sha(temp)!=expected_sha256:raise ValueError('Copied image failed integrity check: '+str(source))
        os.replace(temp,destination)
    finally:
        if temp.exists():temp.unlink()


def image_tensor(path, device='cpu'):
    import torch
    a=np.array(Image.open(path).convert('RGB'),dtype=np.float32)/255
    return torch.from_numpy(a).permute(2,0,1).unsqueeze(0).contiguous().to(device)

def save_tensor(x,path):
    a=x.detach().float().squeeze(0).permute(1,2,0).clamp(0,1).cpu().numpy()
    save_pil(Image.fromarray(np.rint(a*255).astype(np.uint8)),path)

def save_pil(img,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    img.convert('RGB').save(temp,format='PNG'); os.replace(temp,path)

def csv_write(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=sorted({k for row in rows for k in row})
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rows)

def runtime():
    import importlib.metadata as md
    result={'python':platform.python_version()}
    for p in ['torch','torchvision','diffusers','transformers','piq','numpy','Pillow']:
        try:result[p]=md.version(p)
        except md.PackageNotFoundError:pass
    try:
        import torch
        result['cuda']=torch.version.cuda
        if torch.cuda.is_available(): result['gpu']=torch.cuda.get_device_name(0)
    except ImportError:pass
    return result

def code_identity():
    files=sorted((ROOT/'reviewlab').glob('*.py'))+sorted((ROOT/'vendor').rglob('*.py'))
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files}
    alias_path=ROOT/'logging_identity.json'
    if alias_path.exists():
        for name,entry in read(alias_path).items():
            if hashes.get(name)==entry['logging_sha256']:
                if entry['original_sha256'] is None:hashes.pop(name)
                else:hashes[name]=entry['original_sha256']
    return digest(hashes)

def load_manifest(path):
    path=Path(path).resolve(); m=read(path)
    assert m['schema']==1
    seen=set()
    for row in m['images']:
        if row['id'] in seen:raise ValueError('Duplicate image ID')
        seen.add(row['id'])
        p=path.parent/row['clean']
        if sha(p)!=row['clean_sha256']:raise ValueError(f'Clean image changed: {p}')
    return m,path.parent

def valid_record(path,root):
    """Invalid cache records are retryable; input collection remains strict."""
    try:
        r=read(path)
        if not isinstance(r,dict) or r.get('status')!='ok':return False
        if not r.get('image') or not r.get('image_sha256'):return False
        if any(part in ('protected','edits','diagnostics') for part in Path(path).resolve().relative_to(Path(root).resolve()).parts[:-1]):
            if not r.get('clean') or not r.get('clean_sha256'):return False
        for key in ['image','clean','original_clean','original_protected']:
            if key in r:
                p=Path(root)/r[key]
                if not p.is_file() or sha(p)!=r[key+'_sha256']:return False
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False


def complete_metrics(record):
    import math
    if record.get('status')!='ok':return False
    vals=record.get('values',{})
    for key in METRICS:
        value=vals.get(key)
        if key=='PSNR' and value=='inf':continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):return False
    return True


def valid_metric_record(path):
    try:return complete_metrics(read(path))
    except (OSError,ValueError,TypeError,AttributeError):return False


def collect_records(roots,kind):
    records={}
    for root in roots:
        root=Path(root).resolve()
        for p in sorted((root/kind).rglob('*.json')):
            r=read(p)
            if r.get('status')!='ok':continue
            if not valid_record(p,root):raise ValueError(f'Corrupt/stale record: {p}')
            if r['id'] in records:
                prev=records[r['id']][1]
                if r!=prev:raise ValueError(f'Conflicting record {r["id"]}; do not combine distinct reruns')
            else:records[r['id']]=(root,r)
    return list(records.values())


def normalize_source(source):
    aliases={v:k for k,v in MODELS.items()}
    aliases.update({'instruct_pix2pix':'ip2p','instruct-pix2pix':'ip2p','FLUX.1-Kontext-dev':'flux'})
    return aliases.get(source,source)

def source_relation(source,target):
    source=normalize_source(source);target=normalize_source(target)
    if source=='model_agnostic' and target in MODELS:return 'model_agnostic'
    if source not in MODELS or target not in MODELS:return 'unknown'
    return 'same_model' if source==target else 'cross_model'

def path_token(value):
    import re
    text='unknown' if value is None else str(value)
    safe=re.sub(r'[^A-Za-z0-9_.-]+','_',text).strip('.') or 'unknown'
    return safe if safe==text and len(safe)<=96 else safe[:70]+'_'+digest(text)[:10]

def condition_path(source,method,epsilon,target=None,experiment=None,removal=None,seed=None):
    """Human-readable labels plus hash filenames; records remain authoritative."""
    eps='not_declared' if epsilon is None else (format(epsilon,'g') if isinstance(epsilon,(float,int)) else str(epsilon))
    parts=[]
    if experiment:parts.append(path_token(experiment))
    parts.append('source_'+path_token(normalize_source(source)))
    if target is not None:parts.append('target_'+path_token(target))
    parts.extend(['method_'+path_token(method),'epsilon_'+path_token(eps)])
    if removal:
        parts.append('removal_'+path_token(removal['transform']))
        if removal.get('purification_seed') is not None:parts.append('purification_seed_'+str(removal['purification_seed']))
    if seed is not None:parts.append('seed_'+str(seed))
    return '/'.join(parts)

def edit_experiment(source,target,removal=None):
    rel=source_relation(source,target)
    mode={'same_model':'direct','cross_model':'transfer','unknown':'source_unverified','model_agnostic':'model_agnostic_evaluation'}[rel]
    return ('removal_' if removal else '')+mode


def validate_edit_pair(e,p,c):
    """Reject cross-method/condition links, while reading legacy records lacking labels."""
    if e.get('role')!='protected' or c.get('role')!='clean':raise ValueError('Invalid protected/clean edit roles')
    for field,expected in [('protection_id',p['id']),('image_id',p['image_id']),('method',p.get('method')),('source',p.get('source')),('epsilon',p.get('epsilon'))]:
        if field in e and e[field]!=expected:raise ValueError('Edit/protection mismatch: '+field)
    for field in ['settings','seed','prompt']:
        if e.get(field)!=c.get(field):raise ValueError('Paired clean edit mismatch: '+field)
    if e.get('prompt')!=p.get('prompt'):raise ValueError('Edit/protection mismatch: prompt')
    spec=e.get('spec',{})
    for field,expected in [('protection_id',p['id']),('input_sha256',p['image_sha256']),('clean_sha256',p['clean_sha256'])]:
        if field in spec and spec[field]!=expected:raise ValueError('Edit provenance mismatch: '+field)
    if e.get('clean_sha256')!=c.get('clean_sha256'):raise ValueError('Paired clean reference mismatch')
    cspec=c.get('spec',{})
    if 'input_sha256' in cspec and cspec['input_sha256']!=p['clean_sha256']:raise ValueError('Paired clean input mismatch')
