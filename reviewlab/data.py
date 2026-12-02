from pathlib import Path
import csv, random
from PIL import Image, ImageOps
from .common import sha, digest, write, save_pil

def prepare(clean_root,prompt_root,out,per_category=None,seed=20261126,size=512,counts=None):
    out=Path(out);clean_root=Path(clean_root);prompt_root=Path(prompt_root)
    if (out/'manifest.json').exists(): raise FileExistsError('Manifest already exists; use a new output directory')
    if counts is not None and per_category is not None:raise ValueError('Choose counts or per_category, not both')
    counts=counts if counts is not None else ({c:per_category for c in ['human','animal','object']} if per_category is not None else {'human':70,'animal':15,'object':15})
    if set(counts)!={'human','animal','object'} or any(type(n) is not int or n<1 for n in counts.values()):
        raise ValueError('Provide positive integer counts for human, animal, object')
    rng=random.Random(seed); rows=[]
    for cat in ['human','animal','object']:
        with (prompt_root/f'run_log_{cat}.csv').open(newline='',encoding='utf-8-sig') as f:
            pairs=[r for r in csv.reader(f) if r and r[0].lower() not in ['image','filename']]
        mapping={}
        for r in pairs:
            if len(r)!=2:raise ValueError(f'Expected filename,prompt: {r}')
            if r[0] in mapping:raise ValueError(f'Duplicate prompt filename: {r[0]}')
            mapping[r[0]]=r[1]
        names=sorted(p.name for p in (clean_root/cat).iterdir() if p.name in mapping)
        if len(names)<counts[cat]:raise ValueError(f'Insufficient images in {cat}')
        for name in sorted(rng.sample(names,counts[cat])):
            original=clean_root/cat/name
            ident=cat+'_'+digest({'name':name,'bytes':sha(original)})[:16]
            img=Image.open(original).convert('RGB')
            # Common evaluation preprocessing, explicit and identical for every method.
            img=ImageOps.fit(img,(size,size),method=Image.Resampling.BILINEAR)
            rel=f'clean/{ident}.png';save_pil(img,out/rel)
            rows.append({'id':ident,'category':cat,'original_name':name,'original_sha256':sha(original),
                         'prompt':mapping[name],'clean':rel,'clean_sha256':sha(out/rel)})
    m={'schema':1,'category_counts':counts,'selection_seed':seed,'preprocessing':f'RGB center-fit bilinear {size}x{size}',
       'images':rows}
    write(out/'manifest.json',m); return m
