import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Audited ImagePatriot reviewer pilot');sub=p.add_subparsers(dest='command',required=True)
    def out(s):s.add_argument('--out',required=True)
    def roots(s):s.add_argument('--roots',nargs='+',required=True);out(s)
    def gpu(s):s.add_argument('--device',default='cuda');s.add_argument('--limit',type=int)
    def rev(s):s.add_argument('--revision',default=None,help='Pin a Hugging Face commit for reproducibility')
    s=sub.add_parser('prepare-folders');s.add_argument('--config',required=True);out(s);s.add_argument('--counts',nargs=3,type=int,default=[70,15,15]);s.add_argument('--seed',type=int,default=20261126)
    s=sub.add_parser('prepare');s.add_argument('--clean-root',required=True);s.add_argument('--prompt-root',required=True);out(s)
    g=s.add_mutually_exclusive_group();g.add_argument('--per-category',type=int);g.add_argument('--counts',nargs=3,type=int,metavar=('HUMAN','ANIMAL','OBJECT'),help='Default: 70 15 15');s.add_argument('--seed',type=int,default=20261126);s.add_argument('--size',type=int,default=512)
    s=sub.add_parser('generate');s.add_argument('--manifest',default='pilot/manifest.json');out(s);gpu(s);rev(s)
    s.add_argument('--suite',choices=['baseline','ablation','target'],default='baseline');s.add_argument('--epsilon',nargs='+',type=int,choices=[8,16],default=[8,16])
    s.add_argument('--source',choices=['ip2p','flux','sd15'],default='ip2p');s.add_argument('--methods');s.add_argument('--include-editshield',action='store_true');s.add_argument('--steps',type=int);s.add_argument('--dry-run',action='store_true')
    s=sub.add_parser('import');s.add_argument('--manifest',default='pilot/manifest.json');s.add_argument('--csv',required=True);out(s)
    s=sub.add_parser('edit');roots(s);gpu(s);rev(s);s.add_argument('--target',choices=['ip2p','flux'],required=True);s.add_argument('--precision',choices=['fp16','bf16','nf4'],required=True)
    s.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);s.add_argument('--steps',type=int,required=True);s.add_argument('--guidance',type=float,required=True);s.add_argument('--image-guidance',type=float,default=1.5);s.add_argument('--dry-run',action='store_true')
    s=sub.add_parser('metrics');roots(s);gpu(s)
    s=sub.add_parser('judge');roots(s);gpu(s);rev(s);s.add_argument('--model',default='Qwen/Qwen3-VL-8B-Instruct');s.add_argument('--quantized',action='store_true')
    s=sub.add_parser('report');roots(s);s.add_argument('--gallery-limit',type=int,default=60);s.add_argument('--quality-caliper',type=float,default=0.01)
    s=sub.add_parser('remove');roots(s);gpu(s)
    s.add_argument('--transforms',nargs='+',default=['identity','jpeg95','jpeg85','jpeg75','gaussian0.5','gaussian1','gaussian1.5','resize256','resize384'])
    s.add_argument('--purification-seeds',nargs='+',type=int,default=[0]);s.add_argument('--checkpoint-dir',default='pretrained/guided_diffusion')
    s.add_argument('--methods',help='Optional comma-separated exact method names; default all supplied methods')
    s.add_argument('--require-methods',nargs='+',help='Fail if any named baseline is absent')
    s.add_argument('--dry-run',action='store_true')
    s=sub.add_parser('diagnostics');roots(s);gpu(s);rev(s)
    s.add_argument('--encoder',choices=['source','ip2p','flux','sd15'],default='source')
    s.add_argument('--latent-seeds',nargs='*',type=int,default=[0]);s.add_argument('--clip-model',default='openai/clip-vit-base-patch32');s.add_argument('--clip-revision');s.add_argument('--dry-run',action='store_true')
    s=sub.add_parser('human-export');roots(s);s.add_argument('--protocol-file',required=True);s.add_argument('--seed',type=int,default=20261126);s.add_argument('--limit',type=int)
    s=sub.add_parser('human-import');s.add_argument('--packet',required=True);s.add_argument('--responses',nargs='+',required=True);out(s);s.add_argument('--min-raters',type=int,default=3)
    sub.add_parser('preflight');sub.add_parser('verify-sources')
    a=p.parse_args()
    from .phase_log import PhaseLog
    with PhaseLog(a):
        if hasattr(a,'min_raters') and a.min_raters<1:p.error('--min-raters must be positive')
        if a.command=='prepare-folders':
            from .folders import prepare_folders
            prepare_folders(a)
        elif a.command=='prepare':
            from .data import prepare
            print(len(prepare(a.clean_root,a.prompt_root,a.out,a.per_category,a.seed,a.size,dict(zip(['human','animal','object'],a.counts)) if a.counts else None)['images']),'images prepared')
        elif a.command=='generate':
            from .generate import generate
            generate(a)
        elif a.command=='import':
            from .generate import import_images
            import_images(a)
        elif a.command=='human-export':
            from .human import human_export
            human_export(a)
        elif a.command=='human-import':
            from .human import human_import
            human_import(a)
        elif a.command=='diagnostics':
            from .diagnostics import diagnostics
            diagnostics(a)
        elif a.command=='remove':
            from .removal import remove
            remove(a)
        elif a.command=='edit':
            from .edit import edit
            edit(a)
        elif a.command=='metrics':
            from .metrics import metrics
            metrics(a)
        elif a.command=='judge':
            from .judge import judge
            judge(a)
        elif a.command=='report':
            from .report import report
            report(a)
        elif a.command=='verify-sources':
            from .common import ROOT,read,sha
            for name,expected in read(ROOT/'vendor/SHA256.json').items():
                if sha(ROOT/name)!=expected:raise RuntimeError('Modified author source: '+name)
            print('All vendored source hashes match')
        else:
            import torch,json
            from .common import runtime
            print(json.dumps(runtime(),indent=2));print('CUDA available:',torch.cuda.is_available())
            if torch.cuda.is_available():print(torch.cuda.get_device_name(), 'VRAM GB:',torch.cuda.get_device_properties(0).total_memory/2**30)
            else:print('CPU tests only; pretrained diffusion and local judge require CUDA.')
if __name__=='__main__':main()
