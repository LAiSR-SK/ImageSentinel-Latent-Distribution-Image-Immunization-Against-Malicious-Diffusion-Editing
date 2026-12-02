from pathlib import Path
from collections import defaultdict
import html, math, os, shutil
from .common import *


def composite(v):
    fields=['instruction_success','required_content_preserved','usable_output']
    if any(v[k]=='no' for k in fields):return 'no'
    if all(v[k]=='yes' for k in fields):return 'yes'
    return 'uncertain'


def estimate(pairs):
    """Image-cluster bootstrap: repeated seeds do not become independent images."""
    by=defaultdict(list)
    for image_id,v in pairs:
        if v is not None and not isinstance(v,str) and math.isfinite(v):by[image_id].append(v)
    x=np.array([np.mean(v) for v in by.values()])
    if not len(x):return None,None,None,0
    if len(x)==1:return float(x[0]),None,None,1
    rng=np.random.default_rng(12345)
    b=rng.choice(x,size=(2000,len(x)),replace=True).mean(axis=1)
    return float(x.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975)),len(x)


def pareto(points):
    # x=distortion (minimize), y=protection/disruption (maximize).
    return [not any(x2<=x and y2>=y and (x2<x or y2>y) for x2,y2 in points) for x,y in points]


def _records(roots,kind):
    found={};status=[]
    for root in roots:
        for path in sorted((Path(root)/kind).rglob('*.json')):
            r=read(path);status.append({'stage':kind,'id':r.get('id',path.stem),'status':r.get('status'),
                                       'path':str(path),'error':r.get('error',json.dumps(r.get('errors',{})))})
            if r.get('status') not in ['ok','partial']:continue
            if r['id'] in found and r!=found[r['id']]:raise ValueError('Conflicting duplicate record '+r['id'])
            found[r['id']]=r
    return list(found.values()),status


def budget_fields(p):
    eps=p.get('epsilon')
    value=p.get('original_max_pixel_change') if p.get('removal') else p.get('max_pixel_change')
    measured=value*255 if isinstance(value,(int,float)) else None
    within=None if eps is None or measured is None else measured<=eps+255e-6
    return dict(declared_epsilon_255=eps,measured_protection_max_difference_255=measured,
                within_declared_budget=within,budget_status='not_declared' if eps is None else
                'unknown' if within is None else 'within_declared' if within else 'exceeds_declared')


def regeneration_fields(p):
    info=p.get('png_regeneration',{})
    record=info.get('generated_record',{})
    return dict(input_origin='regenerated_png' if info else 'retained_or_other',
                regeneration_record_id=record.get('id'),
                regeneration_config=json.dumps(record.get('config',{}),sort_keys=True) if info else '',
                regeneration_historical_equivalence=info.get('historical_optimizer_equivalence',''))


def report(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    protected=collect_records(args.roots,'protected');edits=collect_records(args.roots,'edits')
    pmap={p['id']:(root,p) for root,p in protected};emap={e['id']:(root,e) for root,e in edits}
    ms,coverage=_records(args.roots,'metrics');js,cov=_records(args.roots,'judgments');coverage+=cov
    for stage in ['protected','edits']:
        _,cov=_records(args.roots,stage);coverage+=cov
    q={};dis={};extra={};judges={};judge_configs=set()
    for m in ms:
        if m['stage'] not in ['quality','disruption']:
            key=(m['protection_id'],m['stage'])
            if key in extra and extra[key]['spec']!=m['spec']:raise ValueError('Multiple removal metric protocols')
            extra[key]=m
            continue
        target=q if m['stage']=='quality' else dis
        key=m['protection_id'] if m['stage']=='quality' else m['edit_id']
        if key in target and target[key]['spec']!=m['spec']:raise ValueError('Multiple metric protocols; report separately')
        target[key]=m
    for j in js:
        cfg={k:v for k,v in j['spec'].items() if k not in ['edit_id','image_sha256','clean_sha256']}
        judge_configs.add(digest(cfg))
        if j['edit_id'] in judges and judges[j['edit_id']]!=j['verdict']:
            raise ValueError('Conflicting judgments for edit '+j['edit_id'])
        judges[j['edit_id']]=j['verdict']
    if len(judge_configs)>1:raise ValueError('Multiple judge configurations found; do not pool them')
    rows=[];links={}
    for eroot,e in edits:
        if e['role']!='protected':continue
        if e['protection_id'] not in pmap:raise ValueError('Missing protection root')
        proot,p=pmap[e['protection_id']];cleanpair=emap.get(e['clean_edit_id'])
        if not cleanpair:raise ValueError('Missing paired clean edit; include its root or retry editing')
        validate_edit_pair(e,p,cleanpair[1])
        qv=q.get(p['id'],{}).get('values',{});dv=dis.get(e['id'],{}).get('values',{})
        j=judges.get(e['id']);cj=judges.get(e['clean_edit_id'])
        row={'protection_id':p['id'],'edit_id':e['id'],'image_id':p['image_id'],'category':p['category'],
             'method':p['method'],'source':p['source'],'target':e['settings']['target'],
             'experiment':edit_experiment(p['source'],e['settings']['target'],p.get('removal')),
             'execution_safety_checker':e.get('execution_settings',e['settings']).get('safety_checker','legacy_not_recorded'),
             'execution_code':e.get('execution_settings',e['settings']).get('code','legacy_not_recorded'),
             'epsilon_pixel_255':p.get('epsilon'),'mask':p['mask'],'seed':e['seed'],
             'removal':p.get('removal',{}).get('transform','none'),
             'purification_seed':p.get('removal',{}).get('purification_seed'),
             'removal_config':digest(p.get('removal',{}))[:12],
             'target_mean':p.get('config',{}).get('target_mean') if p['method'].startswith('target__') else None,
             'target_covariance':p.get('config',{}).get('covariance') if p['method'].startswith('target__') else None,
             'target_lambda':p.get('config',{}).get('kappa') if p['method'].startswith('target__') else None,
             'protection_config':digest(p['config'])[:12],'editing_config':digest(e['settings'])[:12],
             'clean_sha256':p['clean_sha256'],'max_pixel_change':p.get('max_pixel_change'),**budget_fields(p),**regeneration_fields(p),
             'source_target_relation':source_relation(p['source'],e['settings']['target']),
             'has_clean_edit':bool(cleanpair),'has_quality':complete_metrics(q.get(p['id'],{})),'has_disruption':complete_metrics(dis.get(e['id'],{})),
             'clean_edit_success':composite(cj) if cj else 'missing',
             'clean_instruction_success':cj['instruction_success'] if cj else 'missing',
             'protected_edit_success':composite(j) if j else 'missing'}
        for field in ['instruction_success','required_content_preserved','usable_output']:
            row['judge_'+field]=j[field] if j else 'missing'
        for name in METRICS:row['quality_'+name]=qv.get(name);row['disruption_'+name]=dv.get(name)
        for stage in ['clean_preprocessing','input_quality','residual']:
            for name in METRICS:row[stage+'_'+name]=extra.get((p['id'],stage),{}).get('values',{}).get(name)
        rows.append(row);links[e['id']]=(proot,p,eroot,e,cleanpair)
    csv_write(out/'per_image.csv',rows)
    csv_write(out/'coverage.csv',coverage)
    csv_write(out/'png_regeneration_provenance.csv',[dict(protection_id=p['id'],image_id=p['image_id'],method=p['method'],source=p['source'],epsilon=p.get('epsilon'),**regeneration_fields(p)) for _,p in protected if p.get('png_regeneration')])
    # A separate quality table covers generated/imported images even before editing.
    quality_rows=[]
    for _,p in protected:
        quality_rows.append({'protection_id':p['id'],'image_id':p['image_id'],'method':p['method'],
            'source':p['source'],'epsilon_pixel_255':p.get('epsilon'),'mask':p['mask'],
            **q.get(p['id'],{}).get('values',{}),**budget_fields(p),**regeneration_fields(p)})
    csv_write(out/'quality_per_image.csv',quality_rows)
    csv_write(out/'budget_audit.csv',[{k:v for k,v in r.items() if k not in METRICS} for r in quality_rows])
    diagnostics=[]
    for _,p in protected:
        h=p.get('history',[])
        diagnostics.append({'protection_id':p['id'],'image_id':p['image_id'],'method':p['method'],
            'source':p['source'],'epsilon_pixel_255':p.get('epsilon'),'max_pixel_change':p.get('max_pixel_change'),
            'runtime_seconds':p.get('runtime_seconds'),'peak_vram_bytes':p.get('peak_vram_bytes'),
            'loss_first':h[0] if h else None,'loss_last':h[-1] if h else None,
            **p.get('latent_stats',{})})
    csv_write(out/'optimization_diagnostics.csv',diagnostics)
    groups=defaultdict(list)
    keys=['experiment','method','source','target','epsilon_pixel_255','mask','protection_config','editing_config','removal','purification_seed','removal_config','target_mean','target_covariance','target_lambda']
    for row in rows:
        for category in ['ALL',row['category']]:groups[tuple(row[k] for k in keys)+(category,)].append(row)
    summary=[]
    for group,rs in sorted(groups.items(),key=lambda x:str(x[0])):
        s=dict(zip(keys+['category'],group));s['n_images']=len({r['image_id'] for r in rs});s['n_edits']=len(rs)
        s['n_images_regenerated_png']=len({r['image_id'] for r in rs if r['input_origin']=='regenerated_png'})
        s['n_images_exceeding_declared_budget']=len({r['image_id'] for r in rs if r['within_declared_budget'] is False})
        s['n_images_budget_unknown']=len({r['image_id'] for r in rs if r['within_declared_budget'] is None})
        measured=[r['measured_protection_max_difference_255'] for r in rs if r['measured_protection_max_difference_255'] is not None]
        s['measured_protection_max_difference_255']=max(measured) if measured else None
        s['execution_safety_checkers']=','.join(sorted({r['execution_safety_checker'] for r in rs}))
        s['execution_code_versions']=','.join(sorted({r['execution_code'] for r in rs}))
        s['complete_disruption_pairs']=all(r['has_disruption'] for r in rs)
        s['cohort_hash']=digest(sorted({(r['image_id'],r['clean_sha256'],r['seed']) for r in rs}))[:12]
        for stage in ['quality','disruption','clean_preprocessing','input_quality','residual']:
            for metric in METRICS:
                name=stage+'_'+metric
                mean,lo,hi,n=estimate([(r['image_id'],r[name]) for r in rs])
                s[name]=mean;s[name+'_lo']=lo;s[name+'_hi']=hi;s[name+'_n_images']=n
                s[name+'_n_inf']=sum(r[name]=='inf' for r in rs)
        eligible=[r for r in rs if r['clean_edit_success']=='yes']
        judged=[r for r in eligible if r['protected_edit_success'] in ['yes','no']]
        direct_eligible=[r for r in rs if r['clean_instruction_success']=='yes']
        direct=[r for r in direct_eligible if r['judge_instruction_success'] in ['yes','no']]
        mean,lo,hi,n=estimate([(r['image_id'],float(r['judge_instruction_success']=='no')) for r in direct])
        s.update(conditional_instruction_prevention=mean,conditional_instruction_prevention_lo=lo,
                 conditional_instruction_prevention_hi=hi,conditional_instruction_prevention_n_images=n,
                 direct_clean_success_edits=len(direct_eligible),direct_definite_edits=len(direct),
                 direct_uncertain_edits=sum(r['judge_instruction_success']=='uncertain' for r in direct_eligible),
                 direct_missing_edits=sum(r['judge_instruction_success']=='missing' for r in direct_eligible))
        s['direct_judged_cohort_hash']=digest(sorted((r['image_id'],r['clean_sha256'],r['seed']) for r in direct))[:12]
        s['clean_success_edits']=len(eligible)
        s['clean_failed_edits']=sum(r['clean_edit_success']=='no' for r in rs)
        s['clean_uncertain_edits']=sum(r['clean_edit_success']=='uncertain' for r in rs)
        s['clean_missing_edits']=sum(r['clean_edit_success']=='missing' for r in rs)
        definite_clean=s['clean_success_edits']+s['clean_failed_edits']
        s['clean_success_rate']=s['clean_success_edits']/definite_clean if definite_clean else None
        s['conditional_judged_edits']=len(judged)
        s['conditional_uncertain_edits']=sum(r['protected_edit_success']=='uncertain' for r in eligible)
        s['conditional_missing_edits']=sum(r['protected_edit_success']=='missing' for r in eligible)
        s['all_missing_judgments']=sum(r['protected_edit_success']=='missing' for r in rs)
        s['successful_protected_edits']=sum(r['protected_edit_success']=='yes' for r in rs)
        s['failed_protected_edits']=sum(r['protected_edit_success']=='no' for r in rs)
        s['uncertain_protected_edits']=sum(r['protected_edit_success']=='uncertain' for r in rs)
        mean,lo,hi,n=estimate([(r['image_id'],float(r['protected_edit_success']=='no')) for r in judged])
        s.update(conditional_protection=mean,conditional_protection_lo=lo,conditional_protection_hi=hi,
                 conditional_protection_n_images=n)
        s['judged_cohort_hash']=digest(sorted((r['image_id'],r['clean_sha256'],r['seed']) for r in judged))[:12]
        for field in ['instruction_success','required_content_preserved','usable_output']:
            yes=sum(r['judge_'+field]=='yes' for r in rs);no=sum(r['judge_'+field]=='no' for r in rs)
            s[field+'_yes']=yes;s[field+'_no']=no;s[field+'_rate']=yes/(yes+no) if yes+no else None
        summary.append(s)
    # Pareto flags only within identical target/settings/mask/category and complete matched cohorts.
    for y in ['disruption_LPIPS','conditional_protection','conditional_instruction_prevention']:
        buckets=defaultdict(list)
        for i,s in enumerate(summary):
            if s['quality_LPIPS'] is None or s[y] is None:continue
            if s['quality_LPIPS_n_images']!=s['n_images']:continue
            if y=='disruption_LPIPS' and not s['complete_disruption_pairs']:continue
            if y=='conditional_protection' and (s['conditional_uncertain_edits'] or s['conditional_missing_edits']):continue
            if y=='conditional_instruction_prevention' and (s['direct_uncertain_edits'] or s['direct_missing_edits']):continue
            k=(s['experiment'],s['target'],s['editing_config'],s['mask'],s['removal_config'],s['category'],s['cohort_hash'],
               s['judged_cohort_hash'] if y=='conditional_protection' else (s['direct_judged_cohort_hash'] if y=='conditional_instruction_prevention' else ''))
            buckets[k].append(i)
        for indices in buckets.values():
            flags=pareto([(summary[i]['quality_LPIPS'],summary[i][y]) for i in indices])
            for i,f in zip(indices,flags):summary[i]['pareto_'+y]=f
    csv_write(out/'summary.csv',summary)
    # Rebuild derived output directories so removed conditions cannot survive a rerun.
    for name in ['plots','by_condition']:
        folder=out/name
        if folder.exists():shutil.rmtree(folder)
        folder.mkdir()
    _condition_reports(out,summary,rows)
    _plots(out,summary)
    _reviewer_plots(out,summary)
    _html(out,summary,rows,links,coverage,args.gallery_limit)
    from .reviewer_report import reviewer_report
    reviewer_report(out,args.roots,summary,rows,protected,js,getattr(args,'quality_caliper',0.01))
    write(out/'report_metadata.json',{'code':code_identity(),'n_protections':len(protected),'n_edits':len(edits),
          'judge_configs':list(judge_configs),'uncertainty':'95% image-cluster percentile bootstrap; descriptive pilot intervals',
          'primary_endpoint':'conditional_instruction_prevention: clean instruction=yes; protected instruction definite; no means prevented',
          'composite_endpoint':'secondary; instruction AND content preservation AND usability',
          'success_definition':'instruction_success AND required_content_preserved AND usable_output; no overrides uncertain',
          'conditional_denominator':'clean success=yes and protected outcome definite; report exclusions explicitly'})
    print('Report:',out/'index.html')


def _plots(out,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Split plots by editor AND inference settings AND mask. No incompatible pooling.
    buckets=defaultdict(list)
    for s in summary:
        if s['category']=='ALL':buckets[(s['experiment'],s['target'],s['editing_config'],s['mask'],s['removal_config'])].append(s)
    for (experiment,target,cfg,mask,removal_cfg),ss in buckets.items():
        for y,title in [('disruption_LPIPS','Editing disruption (LPIPS; higher = more difference)'),
                        ('conditional_instruction_prevention','Instruction prevention among successful clean instructions'),
                        ('conditional_protection','Composite protection among successful clean edits (secondary)')]:
            valid=[s for s in ss if s['quality_LPIPS'] is not None and s[y] is not None]
            if not valid:continue
            fig,ax=plt.subplots(figsize=(10,7))
            for s in valid:
                name=s['method'];name=name if len(name)<70 else name[:67]+'...'
                ax.scatter(s['quality_LPIPS'],s[y],s=45)
                ax.annotate(f'{name} / {s["source"]} / eps {s["epsilon_pixel_255"]} / {s["protection_config"]}',(s['quality_LPIPS'],s[y]),fontsize=6,xytext=(3,3),textcoords='offset points')
            ax.set_xlabel('Protected-image distortion: LPIPS (lower is better)');ax.set_ylabel(title)
            ax.set_title(f'{experiment} | {target} | {mask} | {ss[0]["removal"]}\nPoints show configurations; no claim of statistical superiority')
            ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'plots'/f'{path_token(experiment)}_{path_token(target)}_{cfg}_{path_token(mask)}_{removal_cfg}_{y}.png',dpi=160);plt.close(fig)


def _html(out,summary,rows,links,coverage,limit):
    esc=lambda v:html.escape(str(v))
    def table(data,columns):
        return '<table><tr>'+''.join('<th>'+esc(k)+'</th>' for k in columns)+'</tr>'+''.join(
          '<tr>'+''.join('<td>'+esc(round(r[k],4) if isinstance(r.get(k),float) else r.get(k,''))+'</td>' for k in columns)+'</tr>' for r in data)+'</table>'
    text='''<!doctype html><meta charset="utf-8"><title>ImagePatriot review experiments</title>
<style>body{font:15px system-ui;max-width:1500px;margin:35px auto;padding:15px;color:#182635}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:8px;border:1px solid #ccd5df}th{background:#eaf1f8}img{max-width:100%}.gallery{display:flex;gap:10px}.gallery figure{width:24%;margin:0}.note{background:#fff1d6;padding:16px}</style>
<h1>Image quality and editing protection</h1><p><a href="condition_index.html">Reports by experiment / model / method / epsilon</a></p><p><a href="reviewer_coverage.html">Reviewer-by-reviewer evidence and outstanding items</a></p><p class="note">Pilot results. Similarity differences measure disruption, not necessarily edit failure. Automated judgments are not a human study. Missing, uncertain, failed, and safety-filtered outputs are not counted as successful protection. Compare only compatible cohorts/settings. All eight metrics appear in summary.csv and per_image.csv.</p>'''
    if any(r.get('input_origin')=='regenerated_png' for r in rows):
        text+='<p class="note">This cohort includes regenerated PNG object protections alongside retained inputs. n_images_regenerated_png reports their count. Current reviewlab settings were used for regeneration; equivalence to historical imported optimizer settings is not established. See <a href="png_regeneration_provenance.csv">regeneration provenance</a> and input_origin in per_image.csv. Do not describe the combined cohort as a verified identical historical optimization protocol.</p>'
    text+='<p>Resumed runs may retain earlier completed edits. execution_safety_checkers and execution_code_versions preserve their execution history; legacy_not_recorded means the old record did not store the checker setting. Editing configuration IDs may be retained for cache continuity.</p><h2>Run coverage</h2>'+table([{'stage':s,'status':st,'count':sum(r['stage']==s and r['status']==st for r in coverage)} for s in ['protected','edits','metrics','judgments'] for st in ['ok','partial','failed']],['stage','status','count'])
    text+='<p class="note">Epsilon labels are declared generation budgets. See <a href="budget_audit.csv">measured budget audit</a>. Rows with n_images_exceeding_declared_budget greater than zero include over-budget inputs accepted explicitly; their results must not be described as strict equal-budget comparisons. Measurements refer to protection before removal preprocessing.</p>'
    text+='<h2>Exact results</h2><p><a href="summary.csv">All eight metrics and intervals</a> · <a href="per_image.csv">Per-image results</a> · <a href="coverage.csv">Coverage and errors</a></p>'
    columns=['experiment','method','source','target','execution_safety_checkers','removal','purification_seed','target_mean','target_covariance','target_lambda','epsilon_pixel_255','mask','category','n_images','n_images_regenerated_png','n_images_exceeding_declared_budget','measured_protection_max_difference_255','quality_LPIPS','quality_PSNR','disruption_LPIPS','conditional_instruction_prevention','direct_definite_edits','conditional_protection','conditional_judged_edits','conditional_uncertain_edits','conditional_missing_edits']
    text+=table(summary,columns)
    for stage in ['quality','disruption','clean_preprocessing','input_quality','residual']:
        text+='<h2>All eight '+stage+' metrics</h2>'+table(summary,['experiment','method','source','target','removal','purification_seed','epsilon_pixel_255','category']+[stage+'_'+m for m in METRICS])
    for plot in sorted((out/'plots').glob('*.png')):text+='<figure><img src="plots/'+plot.name+'"></figure>'
    text+='<h2>Examples (deterministic order, not selected for success)</h2>'
    for r in sorted(rows,key=lambda r:r['edit_id'])[:limit]:
        proot,p,eroot,e,cleanpair=links[r['edit_id']]
        items=[('Original',proot/p.get('original_clean',p['clean'])),('Editor input (protected)',proot/p['image'])]
        if cleanpair:items.append(('Clean edit',cleanpair[0]/cleanpair[1]['image']))
        items.append(('Protected edit',eroot/e['image']))
        text+='<h3>'+esc(p['method'])+' — '+esc(p.get('removal',{}).get('transform','none'))+' — '+esc(p['image_id'])+'</h3><p>'+esc(p['prompt'])+'</p><div class="gallery">'
        for title,path in items:
            dest=out/'gallery'/f'{sha(path)}.png'
            if not dest.exists():save_pil(Image.open(path),dest)
            text+='<figure><a href="gallery/'+dest.name+'" target="_blank"><img loading="lazy" src="gallery/'+dest.name+'"></a><figcaption>'+title+'</figcaption></figure>'
        text+='</div>'
    (out/'index.html').write_text(text,encoding='utf-8')


def _reviewer_plots(out,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    buckets=defaultdict(list)
    for s in summary:
        if s['category']=='ALL':buckets[(s['experiment'],s['source'],s['target'],s['editing_config'],s['mask'])].append(s)
    for key,ss in buckets.items():
        for y in ['conditional_instruction_prevention','conditional_protection','clean_success_rate','input_quality_LPIPS','clean_preprocessing_LPIPS']:
            valid=[s for s in ss if s['removal']!='none' and s.get(y) is not None]
            if not valid:continue
            fig,ax=plt.subplots(figsize=(13,7));names=sorted({s['removal'] for s in valid});positions={n:i for i,n in enumerate(names)}
            series=defaultdict(list)
            for s in valid:series[(s['method'],s['source'],s['epsilon_pixel_255'],s['purification_seed'],s['protection_config'])].append(s)
            for label,rs in series.items():
                rs=sorted(rs,key=lambda s:positions[s['removal']])
                ax.plot([positions[s['removal']] for s in rs],[s[y] for s in rs],'o',label=str(label),markersize=4)
            ax.set_xticks(range(len(names)),names,rotation=35,ha='right');ax.set_ylabel(y);ax.set_title('Removal conditions — compare clean utility alongside protection')
            ax.legend(fontsize=6,bbox_to_anchor=(1.01,1),loc='upper left');fig.tight_layout();fig.savefig(out/'plots'/f'removal_{digest(key)[:12]}_{y}.png',dpi=150);plt.close(fig)
        targets=[s for s in ss if s.get('target_mean')=='zero' and s.get('target_covariance')=='isotropic' and s['method'].startswith('target__')]
        for y in ['quality_LPIPS','conditional_instruction_prevention','conditional_protection','disruption_LPIPS']:
            valid=[s for s in targets if s.get(y) is not None]
            if not valid:continue
            fig,ax=plt.subplots(figsize=(8,5))
            for eps in sorted({s['epsilon_pixel_255'] for s in valid}):
                rs=sorted([s for s in valid if s['epsilon_pixel_255']==eps],key=lambda s:s['target_lambda'])
                ax.plot([s['target_lambda'] for s in rs],[s[y] for s in rs],'o-',label=f'epsilon={eps}')
            ax.set_xscale('log');ax.set_xlabel('Target variance lambda');ax.set_ylabel(y);ax.legend();fig.tight_layout();fig.savefig(out/'plots'/f'lambda_{digest(key)[:12]}_{y}.png',dpi=150);plt.close(fig)


def _condition_reports(out,summary,rows):
    """One labeled HTML/CSV folder per experiment/model/method/budget/config."""
    from .reviewer_report import table
    groups=defaultdict(list)
    keys=['experiment','source','target','method','epsilon_pixel_255','mask','protection_config','editing_config','removal_config']
    for s in summary:groups[tuple(s[k] for k in keys)].append(s)
    index=[]
    for group,ss in groups.items():
        s=ss[0]
        layout=condition_path(s['source'],s['method'],s['epsilon_pixel_255'],target=s['target'],experiment=s['experiment'])
        folder=out/'by_condition'/layout/('mask_'+path_token(s['mask']))/('config_'+s['protection_config']+'__edit_'+s['editing_config']+'__removal_'+s['removal_config'])
        folder.mkdir(parents=True,exist_ok=True)
        rs=[r for r in rows if tuple(r[k] for k in keys)==group]
        csv_write(folder/'summary.csv',ss);csv_write(folder/'per_image.csv',rs)
        title=f"{s['experiment']} | {s['source']} to {s['target']} | {s['method']} | epsilon {s['epsilon_pixel_255']}"
        cols=list(dict.fromkeys(k for row in ss for k in row))
        content='<html><meta charset="utf-8"><style>body{font:14px system-ui}table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #ccd;padding:6px}</style><h1>'+html.escape(title)+'</h1><p>Grouped by recorded configuration. Epsilon is the original protection budget; null means not declared. <a href="summary.csv">Summary CSV</a> | <a href="per_image.csv">Per-image CSV</a></p>'+table(ss,cols)
        if any(r.get('input_origin')=='regenerated_png' for r in rs):
            content+='<p>Regenerated PNG objects are included with retained inputs. See input_origin and regeneration_config in per_image.csv and n_images_regenerated_png in summary.csv. Historical optimizer equivalence is not established; this group shares declared import settings.</p>'
        (folder/'index.html').write_text(content,encoding='utf-8')
        index.append({**{k:s[k] for k in keys},'report':str((folder/'index.html').relative_to(out))})
    csv_write(out/'condition_index.csv',index)
    content='<html><meta charset="utf-8"><h1>Reports by experiment, model, method and epsilon</h1><ul>'
    for r in index:content+='<li><a href="'+html.escape(r['report'],quote=True)+'">'+html.escape(r['report'])+'</a></li>'
    (out/'condition_index.html').write_text(content+'</ul>',encoding='utf-8')
