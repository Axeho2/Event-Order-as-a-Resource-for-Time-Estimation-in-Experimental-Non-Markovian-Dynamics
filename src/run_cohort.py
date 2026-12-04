#!/usr/bin/env python3
"""Resumable per-record worker queue, largest unit counts first."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--records', nargs='*')
    p.add_argument('--variants')
    p.add_argument('--controls', nargs='*', default=[], choices=['run_packets', 'within16'])
    p.add_argument('--control-seed', type=int, default=20261204)
    p.add_argument('--drop-cache', action='store_true')
    p.add_argument('--reuse-previous', action='store_true')
    a = p.parse_args()
    if not 1 <= a.workers <= 2:
        p.error('Use 1 or 2 workers to respect the available memory budget.')
    manifest = pd.read_csv(ROOT / 'cohort_manifest.csv').sort_values('units', ascending=False)
    if a.records:
        manifest = manifest.loc[manifest.record_id.isin(a.records)]
        if len(manifest) != len(set(a.records)):
            p.error('Unknown record IDs')
    pending = manifest.record_id.tolist()
    logs = ROOT / 'logs'; logs.mkdir(exist_ok=True)
    state = {'started_utc': now(), 'workers': a.workers, 'threads_per_worker': a.threads,
             'controls': a.controls, 'control_seed': a.control_seed,
             'order': pending.copy(), 'running': {}, 'completed': {}, 'failed': {}}
    env = os.environ.copy()
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = str(a.threads)
    running = {}
    while pending or running:
        while pending and len(running) < a.workers:
            record = pending.pop(0)
            command = [sys.executable, '-u', str(ROOT / 'src/efficient_runner.py'),
                       '--records', record, '--threads', str(a.threads)]
            if a.variants:
                command += ['--variants', a.variants]
            if a.controls:
                command += ['--controls'] + a.controls + ['--control-seed', str(a.control_seed)]
            if a.drop_cache:
                command += ['--drop-cache']
            if a.reuse_previous:
                command += ['--reuse-previous']
            log = open(logs / f'{record}.log', 'a', buffering=1)
            log.write('\nRUN ' + now() + '\n')
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            running[record] = (process, log, time.monotonic())
            state['running'][record] = {'pid': process.pid, 'started_utc': now()}
            print(json.dumps({'started': record, 'pid': process.pid, 'pending': len(pending)}), flush=True)
        for record, (process, log, start) in list(running.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            log.close(); del running[record]; state['running'].pop(record)
            status = {'returncode': returncode, 'elapsed_seconds': time.monotonic()-start, 'finished_utc': now()}
            state['completed' if returncode == 0 else 'failed'][record] = status
            print(json.dumps({'finished': record, **status}), flush=True)
        state['pending'] = pending
        temporary = ROOT / 'queue_status.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(ROOT / 'queue_status.json')
        if pending or running:
            time.sleep(1)
    print(json.dumps({'all_done': True, 'completed': len(state['completed']), 'failed': len(state['failed'])}), flush=True)
    if state['failed']:
        sys.exit(1)

if __name__ == '__main__':
    main()
