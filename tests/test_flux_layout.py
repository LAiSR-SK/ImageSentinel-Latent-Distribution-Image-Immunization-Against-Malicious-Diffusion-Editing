from types import SimpleNamespace as NS
import csv,os,json,subprocess,sys
from pathlib import Path
import pytest
import torch
from diffusers import AutoencoderKL
from reviewlab.common import *
from reviewlab.generate import generate
from reviewlab.edit import edit
from reviewlab.report import report

@pytest.mark.parametrize('method',['pca_minus','pca_plus'])
@pytest.mark.parametrize('eps',[8,16])
def test_flux_shaped_pca_and_paths(tmp_path,monkeypatch,method,eps):
    import reviewlab.generate as gen
    import reviewlab.edit as ed
    torch.set_num_threads(2);torch.manual_seed(8)
    # FLUX-like 16-channel posterior; random tiny VAE, not pretrained FLUX.
    vae=AutoencoderKL(block_out_channels=(16,32),down_block_types=('DownEncoderBlock2D',)*2,up_block_types=('UpDecoderBlock2D',)*2,latent_channels=16,norm_num_groups=8,sample_size=64).eval().requires_grad_(False)
    def load(source,*a,**kw):assert source=='flux';return vae
    monkeypatch.setattr(gen,'load_vae',load)
    data=tmp_path/'data';save_tensor(torch.randint(0,256,(1,3,64,64)).float()/255,data/'x.png')
    write(data/'manifest.json',dict(schema=1,images=[dict(id='i',category='human',prompt='Turn red',clean='x.png',clean_sha256=sha(data/'x.png'))]))
    out=tmp_path/'run'
    a=NS(manifest=data/'manifest.json',out=out,suite='baseline',epsilon=[eps],source='flux',methods=method,steps=2,include_editshield=False,device='cpu',revision='test',limit=None,dry_run=False)
    generate(a);records=collect_records([out],'protected');assert len(records)==1
    p=records[0][1];expected=f'baseline/source_flux/method_{method}/epsilon_{eps}'
    path=next((out/'protected').rglob('*.json'));assert expected in str(path)
    assert p['source']=='flux' and p['max_pixel_change']<=eps/255+1e-6
    assert expected in p['image']
    before=path.read_bytes();generate(a);assert path.read_bytes()==before
    class FakeEditor:
        def __call__(self,**kw):return NS(images=[kw['image']],nsfw_content_detected=[False])
    monkeypatch.setattr(ed,'load_editor',lambda *a:FakeEditor())
    for target,precision in [('flux','nf4'),('ip2p','fp16')]:
        edit(NS(roots=[out],out=out,target=target,precision=precision,revision='test',steps=2,guidance=3.5,image_guidance=1.5,seeds=[0],device='cpu',limit=None,dry_run=False))
    es=[e for _,e in collect_records([out],'edits') if e['role']=='protected'];assert {e['experiment'] for e in es}=={'direct','transfer'}
    for e in es:
        assert e['method']==method and e['epsilon']==eps
        assert '/'+e['experiment']+'/' in '/'+e['image']
    dest=tmp_path/'report';report(NS(roots=[out],out=dest,gallery_limit=0))
    rs=list(csv.DictReader((dest/'summary.csv').open()));assert {r['experiment'] for r in rs}=={'direct','transfer'}
    assert len(list((dest/'by_condition').rglob('index.html')))==2
    for f in (dest/'by_condition').rglob('index.html'):
        assert 'source_flux' in str(f) and f'method_{method}' in str(f) and f'epsilon_{eps}' in str(f)

def test_nested_and_flat_results_read_together(tmp_path):
    save_tensor(torch.zeros(1,3,32,32),tmp_path/'x.png');h=sha(tmp_path/'x.png')
    for i,path in enumerate(['protected/old.json','protected/baseline/source_flux/method_pca_plus/epsilon_16/new.json']):
        write(tmp_path/path,dict(id=str(i),status='ok',image='x.png',image_sha256=h,clean='x.png',clean_sha256=h))
    assert len(collect_records([tmp_path],'protected'))==2

def test_flux_scripts_dispatch(tmp_path):
    bin=tmp_path/'bin';bin.mkdir();log=tmp_path/'commands.jsonl'
    stub=bin/'python';stub.write_text('#!'+sys.executable+'\nimport sys,os,json\nwith open(os.environ["COMMAND_LOG"],"a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n');stub.chmod(0o755)
    env={**os.environ,'PATH':str(bin)+os.pathsep+os.environ['PATH'],'COMMAND_LOG':str(log),'FLUX_REVISION':'pinned-test'}
    subprocess.run(['bash',str(ROOT/'scripts/smoke_flux_direct.sh'),'custom manifest.json'],env=env,check=True)
    calls=[json.loads(x) for x in log.read_text().splitlines()];gens=[x for x in calls if x[:3]==['-m','reviewlab','generate']]
    assert len(gens)==8
    assert {(x[x.index('--methods')+1],x[x.index('--epsilon')+1]) for x in gens}=={(m,str(e)) for m in ['hmin','hmax','pca_minus','pca_plus'] for e in [8,16]}
    assert all(x[x.index('--source')+1]=='flux' and x[x.index('--manifest')+1]=='custom manifest.json' for x in gens)
    log.write_text('');subprocess.run(['bash',str(ROOT/'scripts/machine2_flux_direct.sh')],env=env,check=True)
    calls=[json.loads(x) for x in log.read_text().splitlines()];g=calls[0];e=calls[1]
    assert '--steps' not in g # Author defaults, no smoke step override.
    assert g[g.index('--source')+1]=='flux' and e[e.index('--target')+1]=='flux'
    assert e[e.index('--out')+1]=='runs/direct_comparison/flux'
    assert all(x[x.index('--revision')+1]=='pinned-test' for x in [g,e])

def test_path_labels_cannot_traverse():
    p=condition_path('../../outside','a/b',None,target='flux',experiment='removal')
    assert '..' not in Path(p).parts and 'epsilon_not_declared' in p
    assert path_token('a/b')!=path_token('a_b')

@pytest.mark.parametrize('name',['machine1_baseline.sh','machine1_ablations.sh','target_distribution.sh','smoke_gpu.sh'])
def test_ip2p_scripts_accept_shared_manifest(tmp_path,name):
    bin=tmp_path/'bin';bin.mkdir();log=tmp_path/'commands.jsonl'
    stub=bin/'python';stub.write_text('#!'+sys.executable+'\nimport sys,os,json\nwith open(os.environ["COMMAND_LOG"],"a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n');stub.chmod(0o755)
    env={**os.environ,'PATH':str(bin)+os.pathsep+os.environ['PATH'],'COMMAND_LOG':str(log)}
    subprocess.run(['bash',str(ROOT/'scripts'/name),'verified cohort.json'],env=env,check=True)
    calls=[json.loads(x) for x in log.read_text().splitlines()]
    gens=[x for x in calls if x[:3]==['-m','reviewlab','generate']]
    assert gens and all(x[x.index('--manifest')+1]=='verified cohort.json' for x in gens)
