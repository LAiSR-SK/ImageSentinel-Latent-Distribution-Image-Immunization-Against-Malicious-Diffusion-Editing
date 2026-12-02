import os,sys,json,subprocess
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from reviewlab.common import ROOT
from reviewlab.methods import gaussian_kl,ablation_objective,variants
from reviewlab.authors import imagepatriot


def test_ablation_grid_counts_and_component_gradients():
    assert len(variants('ablation'))==30 and len(variants('target'))==20
    rm=torch.zeros(2,3);rv=torch.ones(2,3)
    for component,inactive in [('mean_only',1),('variance_only',0)]:
        mu=torch.full((2,3),.4,requires_grad=True);v=torch.full((2,3),.7,requires_grad=True)
        cfg=dict(component=component,reference='clean',direction='reference_to_pred')
        loss=ablation_objective(cfg,rm,rv)(NS(mean=mu,var=v))
        grads=torch.autograd.grad(loss,(mu,v),allow_unused=True)
        assert grads[inactive] is None
        assert grads[1-inactive].abs().sum()>0


def test_ce_kl_relation_and_documented_floor_difference():
    ip=imagepatriot();rm=torch.zeros(4,dtype=torch.float64);rv=torch.ones_like(rm)
    mu=torch.full_like(rm,.5,requires_grad=True);v=torch.full_like(rm,.8,requires_grad=True)
    ce=ip.diagonal_gaussian_cross_entropy(rm,rv,mu,v);kl=gaussian_kl(rm,rv,mu,v)
    a=torch.autograd.grad(ce,(mu,v),retain_graph=True);b=torch.autograd.grad(kl,(mu,v))
    for x,y in zip(a,b):torch.testing.assert_close(x,2*y)
    # The numerical floors differ for extremely small reference variances;
    # preserve and document the running experiment rather than silently changing it.
    tiny=torch.full_like(rv,1e-12);pred=torch.full_like(rv,1e-7,requires_grad=True)
    x=ip.diagonal_gaussian_cross_entropy(rm,tiny,rm,pred);y=gaussian_kl(rm,tiny,rm,pred)
    gx=torch.autograd.grad(x,pred,retain_graph=True)[0];gy=torch.autograd.grad(y,pred)[0]
    assert not torch.allclose(gx,2*gy)


def stub(tmp_path,fail=''):
    bindir=tmp_path/'bin';bindir.mkdir();log=tmp_path/'commands.jsonl'
    p=bindir/'python';p.write_text('#!'+sys.executable+'\nimport sys,os,json\nwith open(os.environ["COMMAND_LOG"],"a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\nif os.environ.get("FAIL_PHASE") and os.environ["FAIL_PHASE"] in sys.argv:sys.exit(7)\n');p.chmod(0o755)
    return log,{**os.environ,'PATH':str(bindir)+os.pathsep+os.environ['PATH'],'COMMAND_LOG':str(log),'FAIL_PHASE':fail}


def test_machine2_both_studies_and_stop_on_failure(tmp_path):
    log,env=stub(tmp_path)
    cmd=['bash',str(ROOT/'scripts/machine2_ablations.sh'),'both','prepared_study/manifest.json']
    subprocess.run(cmd,env=env,check=True)
    calls=[json.loads(s) for s in log.read_text().splitlines()];runs=[x for x in calls if x[:2]==['-m','reviewlab']]
    assert [x[2] for x in runs]==['generate','edit','metrics','report']*2
    gens=[x for x in runs if x[2]=='generate']
    assert [x[x.index('--suite')+1] for x in gens]==['ablation','target']
    assert all(x[x.index('--manifest')+1]=='prepared_study/manifest.json' for x in gens)
    assert all(x[x.index('--source')+1]=='ip2p' for x in gens)
    log.write_text('');env['FAIL_PHASE']='generate'
    assert subprocess.run(cmd,env=env).returncode==7
    assert len(log.read_text().splitlines())==2 # cohort check and failing generation only


def test_machine1_resume_starts_at_requested_phase(tmp_path):
    log,env=stub(tmp_path)
    subprocess.run(['bash',str(ROOT/'scripts/machine1_resume.sh'),'metrics'],env=env,check=True)
    calls=[json.loads(s) for s in log.read_text().splitlines()]
    assert [x[2] for x in calls if x[:2]==['-m','reviewlab']]==['metrics','report']
    assert not any('regenerate_object_png.py' in x for x in calls)


def test_reviewer_table_includes_joint_control_and_no_unverified_paper_claim(tmp_path):
    from reviewlab.reviewer_report import reviewer_report
    label='hmax__reference_to_pred__clean__1.0__full'
    summary=[dict(method=label,source='ip2p',target='ip2p',category='ALL',removal='none')]
    reviewer_report(tmp_path,[],summary,[],[],[],.01)
    text=(tmp_path/'reviewer_coverage.html').read_text()
    component_section=text.split('<h2 id="components">')[1].split('<h2 id="target">')[0]
    assert label in component_section
    assert 'Verified original paper' not in text
    assert 'requires manuscript verification' in text
