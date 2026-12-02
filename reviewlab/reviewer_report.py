"""Trace every experimental review request to evidence, not implementation claims."""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import html,shutil
from .common import *

def table(rows,columns):
    esc=lambda x:html.escape(str(x))
    return '<table><tr>'+''.join('<th>'+esc(c)+'</th>' for c in columns)+'</tr>'+''.join('<tr>'+''.join('<td>'+esc(r.get(c,''))+'</td>' for c in columns)+'</tr>' for r in rows)+'</table>'

def quality_match(rows,caliper):
    from .report import estimate
    if caliper<0:raise ValueError('Quality caliper must be nonnegative')
    # Compare fixed configuration pairs; never pick a configuration by edit outcome.
    buckets=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        if r['removal'] not in ['none','identity']:continue
        bucket=(r['target'],r['editing_config'],r['mask'],r['removal'],r.get('experiment',edit_experiment(r['source'],r['target'])))
        config=(r['method'],r['source'],r['epsilon_pixel_255'],r['protection_config'])
        buckets[bucket][config][(r['image_id'],r['clean_sha256'],r['seed'])]=r
    output=[]
    for bucket,configs in buckets.items():
        for ca,cb in combinations(sorted(configs,key=str),2):
            if ca[0]==cb[0]:continue
            shared=configs[ca].keys()&configs[cb].keys();pairs=[]
            for key in shared:
                a,b=configs[ca][key],configs[cb][key];x,y=a['quality_LPIPS'],b['quality_LPIPS']
                if isinstance(x,(float,int)) and isinstance(y,(float,int)) and abs(x-y)<=caliper:pairs.append((a,b))
            direct=[(a,b) for a,b in pairs if a['clean_instruction_success']=='yes' and b['clean_instruction_success']=='yes' and a['judge_instruction_success'] in ['yes','no'] and b['judge_instruction_success'] in ['yes','no']]
            mean,lo,hi,n=estimate([(a['image_id'],float(a['judge_instruction_success']=='no')-float(b['judge_instruction_success']=='no')) for a,b in direct])
            gaps=[(a['image_id'],abs(a['quality_LPIPS']-b['quality_LPIPS'])) for a,b in pairs]
            output.append(dict(experiment=bucket[4],target=bucket[0],editing_config=bucket[1],mask=bucket[2],removal=bucket[3],method_a=ca[0],source_a=ca[1],epsilon_a=ca[2],config_a=ca[3],method_b=cb[0],source_b=cb[1],epsilon_b=cb[2],config_b=cb[3],caliper=caliper,
                common_images=len({k[0] for k in shared}),matched_images=len({a['image_id'] for a,b in pairs}),matched_edits=len(pairs),
                definite_instruction_pairs=len(direct),mean_quality_gap=estimate(gaps)[0],instruction_prevention_difference_a_minus_b=mean,lo=lo,hi=hi,n_images=n))
    return output

def reviewer_report(out,roots,summary,rows,protected,judgments,caliper):
    matched=quality_match(rows,caliper);csv_write(out/'quality_matched.csv',matched)
    diagnostics=[];quality=[];quality_protocols=set()
    for root in roots:
        for path in (Path(root)/'diagnostics').rglob('*.json'):
            r=read(path)
            if r.get('status')=='ok':diagnostics.append(r['row'])
        for path in (Path(root)/'human_quality').rglob('*.json'):
            r=read(path)
            if r.get('status')=='ok':
                quality.append(r['row']);quality_protocols.add(digest(r['spec']))
    if len(quality_protocols)>1:raise ValueError('Multiple human quality protocols; report separately')
    diagnostics=list({digest(r):r for r in diagnostics}.values())
    unique_quality={}
    for r in quality:
        if r['task_id'] in unique_quality and unique_quality[r['task_id']]!=r:raise ValueError('Conflicting human quality ratings for task '+r['task_id'])
        unique_quality[r['task_id']]=r
    quality=list(unique_quality.values())
    linked=[]
    dm=defaultdict(list)
    for d in diagnostics:dm[d['protection_id']].append(d)
    for r in rows:
        for d in dm[r['protection_id']]:
            linked.append({**d,'edit_id':r['edit_id'],'target':r['target'],'editing_seed':r['seed'],
                'clean_instruction_success':r['clean_instruction_success'],'protected_instruction_success':r['judge_instruction_success']})
    csv_write(out/'semantic_edit_link.csv',linked)
    csv_write(out/'semantic_diagnostics.csv',diagnostics);csv_write(out/'human_quality.csv',quality)
    human_summary=[];hqgroups=defaultdict(list)
    for r in quality:
        for cat in ['ALL',r['category']]:hqgroups[(r['method'],r['source'],r['epsilon'],r['mask'],digest(r['config']),cat)].append(r)
    for key,rs in hqgroups.items():
        s=dict(zip(['method','source','epsilon','mask','protection_config','category'],key));s['n_images']=len({r['image_id'] for r in rs})
        for field in ['noticeable_difference','acceptable_quality']:
            counts={v:sum(r[field]==v for r in rs) for v in ['yes','no','uncertain']}
            s.update({field+'_'+k:v for k,v in counts.items()})
            s[field+'_rate']=counts['yes']/(counts['yes']+counts['no']) if counts['yes']+counts['no'] else None
        human_summary.append(s)
    csv_write(out/'human_quality_summary.csv',human_summary)
    methods=sorted({p['method'] for _,p in protected});expected=['hmin','hmax','pca_minus','pca_plus','editshield_eot_c_official','Diff-Protect','DiffVax','DiffusionGuard']
    method_coverage=[]
    for method in expected:
        ps=[p for _,p in protected if p['method']==method]
        method_coverage.append(dict(method=method,protected_records=len(ps),unique_images=len({p['image_id'] for p in ps}),budgets=str(sorted({str(p.get('epsilon')) for p in ps})),removal_conditions=str(sorted({p.get('removal',{}).get('transform','none') for p in ps})),masks=str(sorted({p['mask'] for p in ps})),status='data present; inspect counts' if ps else 'no supplied results'))
    csv_write(out/'method_coverage.csv',method_coverage)
    category_groups=defaultdict(list)
    for _,p in protected:
        config=p['config']
        while isinstance(config,dict) and 'protection' in config:config=config['protection']
        supported=tuple(config.get('supported_categories',['human','animal','object']))
        category_groups[(p['method'],p['source'],p.get('epsilon'),p['mask'],supported)].append(p)
    category_coverage=[]
    for (method,source,eps,mask,supported),ps in category_groups.items():
        for cat in ['human','animal','object']:
            n=len({p['image_id'] for p in ps if p['category']==cat})
            category_coverage.append(dict(method=method,source=source,epsilon=eps,mask=mask,category=cat,n_images=n,status='not applicable (declared)' if cat not in supported else ('results present' if n else 'no supplied results')))
    csv_write(out/'category_coverage.csv',category_coverage)
    direct_count=sum(r['judge_instruction_success'] in ['yes','no'] for r in rows)
    human_count=sum(j.get('spec',{}).get('judge')=='human_majority' for j in judgments)
    cross=sum(r['source_target_relation']=='cross_model' for r in rows)
    removal=sum(r['removal'] not in ['none','identity'] for r in rows)
    target=sum(r['method'].startswith('target__') for r in rows)
    components=sum('mean_only' in r['method'] or 'variance_only' in r['method'] for r in rows)
    coverage=[
      ('A1 / C novelty','PCA and related baseline comparison',len([r for r in rows if r['method'] in expected[2:]]),'baseline','PCA and EditShield code included; Diff-Protect/DiffVax/DiffusionGuard require supplied outputs. DCT-Shield theoretical-only by agreement. Novelty still needs manuscript argument.'),
      ('A2 / C5 / D1','Requested edit actually succeeds or fails',direct_count,'direct','Primary endpoint is instruction success, independent of style or usability. Composite success is secondary. Missing and uncertain judgments remain excluded and counted.'),
      ('A3 / C7','Human edit-success and perceptual-quality study',human_count+len(quality),'human','Export/import implemented. Only actual ratings count; an automated judge is not a human study. Both edit and quality tasks must receive ratings.'),
      ('B1','Human / animal / object evaluation',len(rows),'categories','100-image cohort: 70/15/15. ALL is image-weighted; report category rows. Nonhuman categories remain small.'),
      ('B2','Epsilon below and above 8','manuscript verification required','budgets','New runs use 8/16. The author reports epsilon 4 in the original paper; verify that table in the manuscript. These runs do not supply a new below-8 experiment. Original numeric results are not pooled with new cohorts/protocols.'),
      ('B3','Readable qualitative examples and metric tables',len(rows),'gallery','Full generated-resolution PNG links in main report; not claimed higher than the 512-square evaluation resolution. Masked/unmasked results stay separate.'),
      ('C quality matching','Compare protection at comparable input quality',sum(r['matched_images'] for r in matched),'qualitymatch','LPIPS caliper subset comparison; predeclare tolerance. Reports overlap and paired differences. This retrospective match is not a prospectively quality-calibrated study; do not claim equal perceptual quality if no overlap.'),
      ('C1 / D4','Distribution changes and semantic information',len(diagnostics),'semantics','VAE reconstructions, all eight metrics, CLIP and latent shifts are diagnostics, not a proof of semantic erasure or mutual-information loss. Interpret alongside editing judgments.'),
      ('C2','Mean-only / variance-only / joint objectives',components,'components','Available for both Hmin/Hmax objectives. Other methods remain unchanged baselines. Inactive objective terms are frozen; actual encoder outputs can co-vary.'),
      ('C3','Zero-mean isotropic target and lambda',target,'target','CE-preserving lambda sweep; shifted/clean means and equal-trace diagonal covariance alternatives. Full correlated covariance is not studied.'),
      ('C4 / D3','Cross-model transfer and encoder knowledge',cross,'transfer','Generate once on the source encoder, edit on another model. Same-model results do not establish transfer; source encoder gradient access remains an assumption.'),
      ('C6','Compression, denoising and diffusion purification',removal,'removal','JPEG, Gaussian smoothing, resize controls and official DiffPure DDPM branch. Report matched clean utility. This fixed preprocessing grid is not a fully adaptive attacker optimization.'),
    ]
    entries=[dict(review=r,requirement=q,evidence_records=n,section=s,status='requires manuscript verification' if isinstance(n,str) else ('results present — inspect coverage' if n else 'implemented; no supplied results'),limit=l) for r,q,n,s,l in coverage]
    csv_write(out/'reviewer_coverage.csv',entries);write(out/'reviewer_coverage.json',entries)
    text='''<!doctype html><meta charset="utf-8"><title>Reviewer evidence audit</title><style>body{font:15px system-ui;max-width:1600px;margin:30px auto;padding:20px}table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #ccd;padding:8px}h2{margin-top:40px}.note{background:#fff1d6;padding:15px}</style><h1>Reviewer-by-reviewer experiment coverage</h1><p><a href="index.html">Full experiment report, all metrics and galleries</a></p><p class="note">Implementation is not evidence. Counts below describe supplied records, not a claim that every expected configuration is complete. No experiment results are fabricated. Human ratings, original-paper results and automated judgments remain distinct.</p>'''
    text+=table(entries,['review','requirement','status','evidence_records','section','limit'])
    text+='<h2 id="baseline">Baseline completeness</h2>'+table(method_coverage,list(method_coverage[0]))
    text+='<h3>Category applicability and coverage</h3><p>Not-applicable categories are not failures or zero protection scores. Compare methods on shared categories and compatible mask settings; do not rank a human-only aggregate against a 100-image aggregate.</p>'+table(category_coverage,['method','source','epsilon','mask','category','n_images','status'])
    core=['experiment','method','source','target','epsilon_pixel_255','mask','category','n_images','quality_LPIPS','quality_PSNR','conditional_instruction_prevention','direct_definite_edits','direct_uncertain_edits','direct_missing_edits','conditional_protection']
    for anchor,title,select in [
      ('direct','Actual instruction prevention',lambda s:True),('categories','Category-specific results',lambda s:s['category']!='ALL'),
      ('budgets','New epsilon 8/16 runs (original-paper evidence is separate)',lambda s:s['category']=='ALL'),
      ('components','Mean / variance / joint controls',lambda s:s['method'].startswith(('hmin__','hmax__')) or s['method'] in ['hmin','hmax']),
      ('target','Target distribution controls',lambda s:s['method'].startswith('target__')),
      ('transfer','Source-to-target matrix',lambda s:source_relation(s['source'],s['target'])=='cross_model'),
      ('removal','Preprocessing/removal conditions and clean utility',lambda s:s['removal']!='none')]:
        cols=core+(['target_mean','target_covariance','target_lambda'] if anchor=='target' else [])+(['removal','purification_seed','clean_success_rate','clean_failed_edits','clean_uncertain_edits','clean_preprocessing_LPIPS','input_quality_LPIPS'] if anchor=='removal' else [])
        text+=f'<h2 id="{anchor}">{title}</h2>'+table([s for s in summary if select(s)],cols)
    text+='<p>Component and direction controls use analytic KL with a 1e-8 floor on both variance arguments. Fixed-reference CE and forward KL have proportional gradients away from differing numerical floors. The author CE implementation floors the predicted variance only; exact numerical equivalence is not asserted when clean reference variances fall below the KL floor. Mean-only/variance-only controls freeze an objective term; the other actual encoder output may still change.</p>'
    text+='<h2 id="qualitymatch">Quality-matched comparisons</h2><p>Matching uses input LPIPS only, before examining edit outcomes. Positive paired difference means more prevented instructions for method A. Cohort overlap and uncertainty must be reported. <a href="quality_matched.csv">Full CSV</a></p>'+table(matched,['experiment','source_a','source_b','method_a','epsilon_a','method_b','epsilon_b','target','mask','caliper','common_images','matched_images','definite_instruction_pairs','mean_quality_gap','instruction_prevention_difference_a_minus_b','lo','hi'])
    text+='<h2 id="semantics">Semantic diagnostics</h2><p>These are proxies, not causal proof. <a href="semantic_edit_link.csv">Join to actual editing judgments</a>. <a href="semantic_diagnostics.csv">All reconstruction metrics and latent statistics</a></p>'+table(diagnostics,['method','image_id','encoder','mode','removal','latent_mean_shift_rms','latent_logvariance_shift_rms','clip_reconstruction_drop','clean_reconstruction_LPIPS','protected_reconstruction_LPIPS'])
    for stage in ['clean_reconstruction','protected_reconstruction','reconstruction_change']:
        text+='<h3>'+stage+': all eight metrics</h3>'+table(diagnostics,['method','image_id','encoder','mode','removal']+[stage+'_'+m for m in METRICS])
    text+='<h2 id="human">Human evaluation</h2><p>Human edit judgment records: '+str(human_count)+'. A human-only report should exclude VLM judgment roots. Quality ratings below are real imported responses; absence means not collected/imported.</p>'+table(quality,['method','image_id','category','epsilon','noticeable_difference','acceptable_quality','n_raters'])
    text+='<h3>Human quality summary</h3>'+table(human_summary,['method','source','epsilon','mask','protection_config','category','n_images','noticeable_difference_rate','noticeable_difference_uncertain','acceptable_quality_rate','acceptable_quality_uncertain'])
    text+='<h2 id="gallery">Qualitative evidence</h2><p>See the full-resolution PNG links and deterministic gallery in <a href="index.html">the main report</a>. No upsampling is represented as new visual evidence.</p>'
    text+='<h2>Manuscript work remains</h2><p>A/C/D: distinguish CE from KL direction/reference and acknowledge prior encoder methods; avoid unsupported semantic-erasure claims. B: explain the existing epsilon sweep and category findings. A/B/C: grammar, terminology, section structure and figure/table explanations require paper edits, not more experiment code. D: explicitly state source encoder access; transfer does not remove that requirement.</p>'
    (out/'reviewer_coverage.html').write_text(text,encoding='utf-8')
