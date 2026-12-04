#!/usr/bin/env python3
"""Reproduce every record and fixed control.

Fits are resumable at the fold/model level. Reproducible feature caches can be
discarded after each record to bound disk use; original data are never removed.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run_record(record, threads, keep_cache=False):
    began = time.monotonic()
    phases = [
        ('main', []),
        ('shuffle', ['--run', 'shuffle', '--shuffle']),
        ('delta0.1', ['--delta-check']),
        ('ties', ['--tie-check']),
        ('deploy', ['--deploy']),
    ]
    summary = []
    for phase, options in phases:
        logpath = ROOT/'logs'/f'{record}_{phase}.log'
        cmd = [sys.executable, str(ROOT/'src/clock_analysis.py'), '--record', record,
               '--threads', str(threads)] + options
        env = dict(os.environ)
        for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            env[key] = str(threads)
        phase_start = time.monotonic()
        with logpath.open('w') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        summary.append({'phase': phase, 'returncode': result.returncode,
                        'seconds': time.monotonic()-phase_start})
        print(f'{record} {phase} exit={result.returncode} '
              f'seconds={summary[-1]["seconds"]:.1f}', flush=True)
        if result.returncode:
            print(logpath.read_text()[-4000:], flush=True)
            return {'record_id': record, 'status': 'failed', 'phase': phase,
                    'phases': summary, 'seconds': time.monotonic()-began}
        if not keep_cache and phase in ('shuffle', 'delta0.1', 'ties'):
            suffix = {'shuffle': '*shuffle1', 'delta0.1': '*delta0.1_shuffle0',
                      'ties': 'tie20261127_*'}[phase]
            for path in (ROOT/'cache'/record).glob(suffix):
                shutil.rmtree(path, ignore_errors=True)
    if not keep_cache:
        shutil.rmtree(ROOT/'cache'/record, ignore_errors=True)
    return {'record_id': record, 'status': 'complete', 'phases': summary,
            'seconds': time.monotonic()-began}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--records', nargs='*')
    p.add_argument('--keep-cache', action='store_true')
    args=p.parse_args()
    for name in ('logs', 'results'):
        (ROOT/name).mkdir(parents=True, exist_ok=True)
    if not (ROOT/'audit/metadata.csv').exists() or len(list((ROOT/'events').glob('*.npz'))) != 29:
        subprocess.run([sys.executable, str(ROOT/'src/prepare_data.py')], check=True)
    metadata=pd.read_csv(ROOT/'audit/metadata.csv')
    records=args.records or metadata.record_id.tolist()
    # Balance the larger records without selecting by an analysis outcome.
    size=metadata.set_index('record_id').units.to_dict()
    records=sorted(records, key=lambda r:size[r], reverse=True)
    out=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_record, r, args.threads, args.keep_cache) for r in records]
        for f in concurrent.futures.as_completed(futures):
            try:
                result=f.result()
            except Exception as e:
                result={'status':'failed', 'exception':repr(e)}
            out.append(result)
            (ROOT/'results/batch_status.json').write_text(json.dumps(out,indent=2))
            print('RECORD_DONE',json.dumps(result),flush=True)
    failed=[r for r in out if r['status']!='complete']
    print(f'Completed {len(out)-len(failed)}/{len(out)} records',flush=True)
    if not failed and not args.records:
        subprocess.run([sys.executable, str(ROOT/'src/summarize_results.py'), '--require-complete-main'], check=True)
        subprocess.run([sys.executable, str(ROOT/'src/bootstrap_sensitivity.py')], check=True)
    sys.exit(bool(failed))


if __name__=='__main__':
    main()
