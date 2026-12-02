from argparse import Namespace
import json
import pytest
from reviewlab.phase_log import PhaseLog, pending_tasks

def test_resume_logging(tmp_path):
    cached={1,2,3}
    with PhaseLog(Namespace(command='edit',out=str(tmp_path))):
        for item in pending_tasks([1,2,3,4,5],lambda x:x in cached):cached.add(item)
    rows=[json.loads(x) for x in next((tmp_path/'logs').glob('*.jsonl')).read_text().splitlines()]
    assert rows[0]['event']=='START' and rows[-1]['event']=='COMPLETE'
    plan=next(r for r in rows if r['event']=='PLAN')
    assert (plan['total'],plan['skipped_completed'],plan['pending'])==(5,3,2)
    ps=[r for r in rows if r['event']=='PROGRESS']
    assert len(ps)==2 and ps[-1]['remaining']==0 and ps[-1]['eta_seconds']==0
    assert ps[0]['eta_seconds'] is not None

def test_failure_interrupt(tmp_path):
    for exc in [ValueError('broken'),KeyboardInterrupt()]:
        with pytest.raises(type(exc)):
            with PhaseLog(Namespace(command='metrics',out=str(tmp_path))):raise exc
    events={json.loads(p.read_text().splitlines()[-1])['event'] for p in (tmp_path/'logs').glob('*.jsonl')}
    assert events=={'FAILED','INTERRUPTED'}

def test_failed_tasks(tmp_path):
    with PhaseLog(Namespace(command='edit',out=str(tmp_path))):
        for item in pending_tasks([1,2],lambda x:False):pass
    rows=[json.loads(x) for x in next((tmp_path/'logs').glob('*.jsonl')).read_text().splitlines()]
    ps=[r for r in rows if r['event']=='PROGRESS']
    assert ps[0]['eta_seconds'] is None and ps[-1]['failed']==2

def test_identity(tmp_path,monkeypatch):
    from reviewlab import common
    import shutil
    old=common.code_identity()
    original=common.read(common.ROOT/'logging_original_hashes.json')
    original.update({str(p.relative_to(common.ROOT)):common.sha(p) for p in (common.ROOT/'vendor').rglob('*.py')})
    assert old==common.digest(original)
    shutil.copytree(common.ROOT/'reviewlab',tmp_path/'reviewlab')
    shutil.copytree(common.ROOT/'vendor',tmp_path/'vendor')
    shutil.copy2(common.ROOT/'logging_identity.json',tmp_path/'logging_identity.json')
    monkeypatch.setattr(common,'ROOT',tmp_path)
    assert common.code_identity()==old
    with (tmp_path/'reviewlab'/'methods.py').open('a') as f:f.write('\n# Unrecognized change\n')
    assert common.code_identity()!=old


def test_cached_scan_time_excluded_from_eta(tmp_path, monkeypatch):
    from reviewlab import phase_log
    clock=[0.0]
    monkeypatch.setattr(phase_log.time,'monotonic',lambda:clock[0])
    done={1}
    def cached(x):
        if x==1:clock[0]+=1000
        return x in done
    with PhaseLog(Namespace(command='edit',out=str(tmp_path)),heartbeat_seconds=100):
        for x in pending_tasks([1,2,3],cached):
            clock[0]+=10
            done.add(x)
    rows=[json.loads(x) for x in next((tmp_path/'logs').glob('*.jsonl')).read_text().splitlines()]
    ps=[r for r in rows if r['event']=='PROGRESS']
    assert ps[0]['eta_seconds']==10
    assert ps[-1]['eta_seconds']==0
