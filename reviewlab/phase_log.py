"""Console phase lifecycle and measured, cache-aware task ETA; no GPU dependencies."""
from collections import Counter, defaultdict
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
import json, os, sys, threading, time, uuid

_active = ContextVar('phase_log', default=None)


def duration(seconds):
    if seconds is None:
        return 'estimating'
    seconds = max(0, round(seconds))
    h, seconds = divmod(seconds, 3600)
    m, s = divmod(seconds, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


class PhaseLog:
    def __init__(self, args, heartbeat_seconds=30):
        self.args = args
        self.phase = args.command
        self.interval = heartbeat_seconds
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.state = {'stage': 'setup / loading / cache scan', 'eta_seconds': None}

    def emit(self, event, **fields):
        with self.lock:
            now = datetime.now(timezone.utc).isoformat(timespec='seconds')
            row = dict(timestamp=now, phase=self.phase, event=event,
                       elapsed_seconds=round(time.monotonic()-self.start, 3), **fields)
            detail = ' | '.join(f'{k}={duration(v) if k.endswith("seconds") else v}' for k,v in row.items() if k not in ('timestamp','phase','event'))
            line = f'[{now}] {self.phase.upper()} {event} | {detail}'
            print(line, flush=True)
            self.text.write(line+'\n'); self.text.flush()
            self.jsonl.write(json.dumps(row, default=str)+'\n'); self.jsonl.flush()

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                self.emit('RUNNING', **self.state)

    def __enter__(self):
        self.start = time.monotonic()
        out = Path(getattr(self.args, 'out', None) or '.') / 'logs'
        out.mkdir(parents=True, exist_ok=True)
        name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+f'_{self.phase}_{os.getpid()}_{uuid.uuid4().hex[:8]}'
        self.text = (out/(name+'.log')).open('w', encoding='utf-8')
        self.jsonl = (out/(name+'.jsonl')).open('w', encoding='utf-8')
        self.token = _active.set(self)
        self.emit('START', output=str(getattr(self.args,'out','.')), configuration=vars(self.args), eta_seconds=None)
        # Record actual source provenance separately from unchanged computation IDs.
        import hashlib
        package=Path(__file__).parent
        self.emit('SOURCE', actual_source_sha256=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sorted(package.glob('*.py')))).hexdigest())
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, error, tb):
        self.stop.set(); self.thread.join(timeout=2)
        try:
            event = 'COMPLETE' if kind is None else ('INTERRUPTED' if issubclass(kind, KeyboardInterrupt) else 'FAILED')
            self.emit(event, **({'error':str(error)} if error else {}), dry_run=bool(getattr(self.args,'dry_run',False)))
        finally:
            self.text.close(); self.jsonl.close(); _active.reset(self.token)
        return False


def _emit(event, **fields):
    logger = _active.get()
    if logger:
        logger.emit(event, **fields)


def pending_tasks(items, cached, group=lambda item:'tasks', on_cached=None):
    """Scan caches before estimating; never count a cache hit as a timed sample."""
    items = list(items)
    pending = []
    skipped = 0
    for item in items:
        if cached(item):
            skipped += 1
            if on_cached: on_cached(item)
        else:
            pending.append(item)
    _emit('PLAN', total=len(items), skipped_completed=skipped, pending=len(pending))
    yield from progress(pending, group=group, label='pending tasks', successful=cached, skipped=skipped)


def progress(items, group=lambda item:'tasks', label='tasks', successful=None, skipped=0):
    items = list(items)
    remaining = Counter(group(item) for item in items)
    samples = defaultdict(list)
    done = good = failed = 0
    logger = _active.get()
    for item in items:
        key = group(item)
        start = time.monotonic()
        if logger:
            with logger.lock:
                logger.state = dict(stage=label, current_group=str(key), processed=done, pending=len(items)-done,
                                    skipped_completed=skipped, eta_seconds=None)
        _emit('TASK_START', group=str(key), task=done+1, pending=len(items)-done)
        yield item
        elapsed = time.monotonic()-start
        ok = successful(item) if successful else True
        done += 1; good += int(ok); failed += int(not ok); remaining[key] -= 1
        if ok: samples[key].append(elapsed)
        # Different methods/transforms can have different costs. Until each remaining
        # group has a successful sample, a whole-phase ETA would be misleading.
        unknown = [g for g,n in remaining.items() if n and not samples[g]]
        eta = None if unknown else sum(n*sum(samples[g])/len(samples[g]) for g,n in remaining.items() if n)
        group_eta = remaining[key]*sum(samples[key])/len(samples[key]) if samples[key] else None
        state = dict(group=str(key), group_remaining=remaining[key], group_eta_seconds=group_eta, stage=label, processed=done, total_pending=len(items), successful=good, failed=failed,
                     remaining=len(items)-done, skipped_completed=skipped, eta_seconds=eta,
                     eta_note='task work only; excludes final report writing; approximate')
        if logger:
            with logger.lock:
                # Heartbeats must not present an old end-of-task estimate as current.
                logger.state = {**state, 'eta_seconds':None, 'stage': 'between tasks / finalizing'}
        _emit('PROGRESS', **state)
    if logger:
        with logger.lock:
            logger.state = dict(stage='finalizing outputs', eta_seconds=None)
