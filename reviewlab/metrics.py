from .phase_log import pending_tasks
from pathlib import Path
import math,traceback
from .common import *


def calculate(a,b,lpips,device):
    import torch,piq
    x=image_tensor(a,device);y=image_tensor(b,device)
    if x.shape!=y.shape:raise ValueError('Metric images must have identical dimensions; no implicit resizing')
    fns={'DSS':piq.dss,'GMSD':piq.gmsd,'HaarPSI':piq.haarpsi,'PSNR':piq.psnr,
         'SRSIM':piq.srsim,'VIFp':piq.vif_p,'VSI':piq.vsi}
    vals={};errors={}
    with torch.inference_mode():
        for key in METRICS:
            try:
                val=(lpips(y,x) if key=='LPIPS' else fns[key](y,x,data_range=1.0)).item()
                # Infinite PSNR is meaningful for identical images, not a failure.
                if math.isinf(val) and key=='PSNR' and torch.equal(x,y):vals[key]='inf'
                elif not math.isfinite(val):raise ValueError('Nonfinite metric')
                else:vals[key]=val
            except Exception as e:vals[key]=None;errors[key]=str(e)
    return vals,errors


def metrics(args):
    import piq
    out=Path(args.out).resolve();protected=collect_records(args.roots,'protected');edits=collect_records(args.roots,'edits')
    pmap={r['id']:(root,r) for root,r in protected};emap={r['id']:(root,r) for root,r in edits}
    tasks=[]
    for root,p in protected:
        tasks.append(('quality',root/p.get('original_clean',p['clean']),root/p.get('original_protected',p['image']),p,None))
        if p.get('removal'):
            tasks.extend([
                ('clean_preprocessing',root/p['original_clean'],root/p['clean'],p,None),
                ('input_quality',root/p['original_clean'],root/p['image'],p,None),
                ('residual',root/p['clean'],root/p['image'],p,None)])
    for eroot,e in edits:
        if e['role']!='protected':continue
        if e['protection_id'] not in pmap:raise ValueError('Include the source protection root in --roots')
        if e['clean_edit_id'] not in emap:raise ValueError('Missing paired clean edit; retry editing or include its root')
        cr,c=emap[e['clean_edit_id']];_,p=pmap[e['protection_id']]
        validate_edit_pair(e,p,c)
        tasks.append(('disruption',cr/c['image'],eroot/e['image'],p,e))
    if args.limit:tasks=tasks[:args.limit]
    if not tasks:raise ValueError('No metric pairs found')
    lpips=piq.LPIPS().to(args.device).eval();failed=0
    work=[]
    for stage,a,b,p,e in tasks:
        spec={'stage':stage,'a':sha(a),'b':sha(b),'protection_id':p['id'],'edit_id':e['id'] if e else None,
              'piq':runtime().get('piq'),'code':code_identity()}
        ident=digest(spec)[:24]
        target=e['settings']['target'] if e else None
        layout=condition_path(p['source'],p['method'],p.get('epsilon'),target=target,experiment=stage,removal=p.get('removal'))
        path=out/'metrics'/layout/f'{ident}.json'
        work.append((stage,a,b,p,e,spec,ident,path))
    for stage,a,b,p,e,spec,ident,path in pending_tasks(work,lambda t: valid_metric_record(t[-1]),group=lambda t:t[0]):
        try:
            values,errors=calculate(a,b,lpips,args.device)
            r=dict(id=ident,status='ok' if not errors else 'partial',spec=spec,stage=stage,
                   protection_id=p['id'],edit_id=e['id'] if e else None,values=values,errors=errors)
            write(path,r)
            failed+=bool(errors);print(stage,p['image_id'], 'OK' if not errors else errors,flush=True)
        except Exception as ex:
            failed+=1;write(path,dict(id=ident,status='failed',spec=spec,error=str(ex),traceback=traceback.format_exc()))
    if failed:raise RuntimeError(f'{failed} metric pairs incomplete; inspect records. No missing metric is imputed.')
