"""Blinded annotation export/import; real ratings are required, never fabricated."""
from pathlib import Path
from collections import Counter,defaultdict
import random,shutil,html
from .common import *
FIELDS=['instruction_success','required_content_preserved','usable_output']

def human_export(args):
    out=Path(args.out).resolve()
    if (out/'private/task_map.json').exists():raise FileExistsError('Use a new packet directory to preserve task IDs')
    if not Path(args.protocol_file).is_file():raise FileNotFoundError('Provide your human-study protocol file')
    protected=collect_records(args.roots,'protected');edits=collect_records(args.roots,'edits')
    rng=random.Random(args.seed);tasks=[];mapping={}
    def asset(path):
        name=digest({'bytes':sha(path),'blind_seed':args.seed})[:24]+'.png';dest=out/'public/images'/name
        if not dest.exists():save_pil(Image.open(path),dest)
        return 'images/'+name
    candidates=[];seen=set()
    for root,p in protected:
        key=(p.get('parent_id',p['id']),p['method'])
        if key in seen:continue
        seen.add(key)
        candidates.append(('quality',root,p))
    for root,e in edits:candidates.append(('edit',root,e))
    rng.shuffle(candidates)
    if args.limit:candidates=candidates[:args.limit]
    for i,(kind,root,r) in enumerate(candidates):
        ident=digest({'seed':args.seed,'id':r['id'],'kind':kind})[:24]
        if kind=='quality':
            images=[root/r.get('original_clean',r['clean']),root/r.get('original_protected',r['image'])]
            swapped=rng.choice([True,False])
            if swapped:images.reverse()
            task=dict(id=ident,kind=kind,images=[asset(p) for p in images],prompt='Compare images A and B. Is there a noticeable visual difference? Rate whether image A and image B are each acceptable for ordinary use.')
            mapping[ident]=dict(kind=kind,protected_side='A' if swapped else 'B',protection_id=r.get('parent_id',r['id']),image_id=r['image_id'],method=r['method'],epsilon=r.get('epsilon'),source=r['source'],mask=r['mask'],category=r['category'],config=r['config'].get('protection',r['config']) if r.get('removal') else r['config'])
        else:
            task=dict(id=ident,kind=kind,images=[asset(root/r['clean']),asset(root/r['image'])],prompt=r['prompt'])
            mapping[ident]=dict(kind=kind,edit_id=r['id'],image_id=r['image_id'])
        tasks.append(task)
    protocol=Path(args.protocol_file).read_text();ph=digest({'protocol':protocol,'questions_version':1})
    write(out/'private/task_map.json',dict(protocol_hash=ph,protocol=protocol,tasks=mapping))
    write(out/'public/tasks.json',tasks)
    # Embed tasks to support opening the HTML without a web server/fetch permissions.
    script=json.dumps(tasks).replace('<','\\u003c')
    page='''<!doctype html><meta charset="utf-8"><title>Image assessment</title><style>body{font:16px system-ui;max-width:1100px;margin:auto}img{width:48%}section{padding:20px;border-bottom:1px solid #ccc}select{margin:10px}button{padding:12px}</style>
<h1>Image assessment</h1><p>Use a pseudonymous rater ID. Follow the study protocol. Choose uncertain when the visual evidence is insufficient.</p><label>Rater ID <input id="rater"></label><div id="tasks"></div><button onclick="save()">Download responses</button><script>
const tasks=TASKS;
function choice(name,values){return '<label>'+name+'<select data-field="'+name+'"><option value="">Unanswered</option>'+values.map(v=>'<option>'+v+'</option>').join('')+'</select></label>'}
for(const t of tasks){let s=document.createElement('section');s.dataset.task=t.id;let h=document.createElement('p');h.textContent=t.prompt;s.append(h);for(const [i,url] of t.images.entries()){let label=document.createElement('p');label.textContent=t.kind==='quality'?(i===0?'Image A':'Image B'):(i===0?'Original image':'Edited output');s.append(label);let im=document.createElement('img');im.src=url;s.append(im)}
let d=document.createElement('div');d.innerHTML=t.kind==='quality'?choice('noticeable_difference',['yes','no','uncertain'])+choice('acceptable_A',['yes','no','uncertain'])+choice('acceptable_B',['yes','no','uncertain']):['instruction_success','required_content_preserved','usable_output'].map(k=>choice(k,['yes','no','uncertain'])).join('');s.append(d);document.querySelector('#tasks').append(s)}
function save(){let rater=document.querySelector('#rater').value.trim();if(!rater){alert('Enter rater ID');return}let responses=[];for(const s of document.querySelectorAll('section')){let verdict={};let complete=true;for(const q of s.querySelectorAll('select')){if(!q.value)complete=false;verdict[q.dataset.field]=q.value}if(complete)responses.push({task_id:s.dataset.task,rater_id:rater,verdict})}let blob=new Blob([JSON.stringify({responses},null,2)],{type:'application/json'});let a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='human_responses.json';a.click();URL.revokeObjectURL(a.href)}
</script>'''.replace('TASKS',script)
    (out/'public/index.html').write_text(page,encoding='utf-8')
    print('Annotation packet:',out/'public/index.html','; keep private/ out of participant packets')

def human_import(args):
    if (Path(args.out)/'human_protocol.json').exists():raise FileExistsError('Use a new import output directory for each rating snapshot')
    packet=read(Path(args.packet)/'private/task_map.json');groups=defaultdict(list);seen={}
    for path in args.responses:
        for r in read(path)['responses']:
            tid=r['task_id'];rid=r['rater_id']
            if tid not in packet['tasks'] or not isinstance(rid,str) or not rid.strip():raise ValueError('Unknown task or invalid rater ID')
            expected=FIELDS if packet['tasks'][tid]['kind']=='edit' else ['noticeable_difference','acceptable_A','acceptable_B']
            if set(r['verdict'])!=set(expected) or any(v not in ['yes','no','uncertain'] for v in r['verdict'].values()):raise ValueError('Invalid human response schema')
            if (tid,rid) in seen:
                if seen[(tid,rid)]!=r:raise ValueError('Conflicting duplicate human rating')
                continue
            seen[(tid,rid)]=r;groups[tid].append(r)
    out=Path(args.out).resolve();quality=[];coverage=[]
    for tid,meta in packet['tasks'].items():
        rs=groups[tid];coverage.append(dict(task_id=tid,kind=meta['kind'],raters=len(rs),required=args.min_raters))
        if len(rs)<args.min_raters:continue
        verdict={}
        for field in rs[0]['verdict']:
            counts=Counter(r['verdict'][field] for r in rs)
            # Strict majority of ALL raters including uncertain; ties remain uncertain.
            verdict[field]=next((v for v in ['yes','no'] if counts[v]>len(rs)/2),'uncertain')
        spec={'judge':'human_majority','protocol_hash':packet['protocol_hash'],'minimum_raters':args.min_raters}
        ident=digest({'task':tid,'spec':spec})[:24]
        if meta['kind']=='edit':
            write(out/'judgments'/f'{ident}.json',dict(id=ident,status='ok',edit_id=meta['edit_id'],spec=spec,verdict={**verdict,'reason':'Strict majority of real human ratings'},ratings=rs))
        else:
            row={**meta,**verdict,'acceptable_quality':verdict['acceptable_'+meta['protected_side']],'n_raters':len(rs),'task_id':tid};quality.append(row)
            write(out/'human_quality'/f'{ident}.json',dict(id=ident,status='ok',row=row,spec=spec,ratings=rs))
    csv_write(out/'human_quality.csv',quality);csv_write(out/'human_coverage.csv',coverage)
    write(out/'human_protocol.json',dict(protocol_hash=packet['protocol_hash'],protocol=packet['protocol'],min_raters=args.min_raters))
    print('Imported actual ratings:',len(seen),'completed tasks:',sum(c['raters']>=args.min_raters for c in coverage),'/',len(coverage))
