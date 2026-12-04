#!/usr/bin/env python3
"""Repeat held-out uncertainty calculations using 240-second temporal clusters.

Reads complete five-fold main predictions only. No features or models are fitted.
By default every one of the 29 catalogued records must be complete before work
begins. --allow-partial processes currently complete records and explicitly logs
the others as pending. Re-running reuses results whose input and method hashes match.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import clock_analysis as analysis


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'cluster240'
EXPECTED_RECORDS = 29
CLUSTER_SECONDS = 240.
BOOTSTRAP_REPLICATES = 1500


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_stamp(path):
    stat = Path(path).stat()
    return (stat.st_size, stat.st_mtime_ns)


def inspect_input(record_id):
    """Check every fold/duration/model/branch and exact paired-window membership."""
    path = ROOT / 'results' / 'main' / record_id / 'predictions.csv.gz'
    result = {'record_id': record_id, 'source': str(path.relative_to(ROOT))}
    if not path.exists():
        return result | {'status': 'pending', 'reason': 'main predictions missing'}
    before = file_stamp(path)
    try:
        columns = ['record_id', 'fold', 'duration_index', 'model', 'branch', 'pair_id']
        data = pd.read_csv(path, usecols=columns)
        after = file_stamp(path)
        if before != after:
            return result | {'status': 'pending', 'reason': 'main predictions changed during inspection'}
        if set(data.record_id.astype(str)) != {record_id}:
            return result | {'status': 'invalid', 'reason': 'record identifiers do not match'}
        columns = ['fold', 'duration_index', 'model', 'branch']
        groups = data.groupby(columns, observed=True).size()
        expected = set(itertools.product(range(analysis.PROTOCOL['n_blocks']),
                                        range(len(analysis.PROTOCOL['durations'])),
                                        ['N', 'Sigma'], [-1, 0, 1]))
        observed = set(groups.index.tolist())
        if observed != expected:
            return result | {'status': 'pending', 'reason': 'five-fold prediction grid incomplete',
                             'observed_groups': len(observed), 'expected_groups': len(expected),
                             'observed_folds': sorted(map(int, data.fold.unique()))}
        if groups.min() < 2:
            return result | {'status': 'invalid', 'reason': 'fewer than two windows in a group'}
        pairs = data.groupby(['fold', 'duration_index', 'pair_id', 'model', 'branch'],
                             observed=True).size().unstack(['model', 'branch'], fill_value=0)
        if pairs.shape[1] != 6 or not (pairs.to_numpy() == 1).all():
            return result | {'status': 'invalid', 'reason': 'models/response branches are not exactly paired'}
        source_hash = sha256_file(path)
        if after != file_stamp(path):
            return result | {'status': 'pending', 'reason': 'main predictions changed while hashing'}
        return result | {'status': 'ready', 'rows': len(data),
                         'source_sha256': source_hash, 'source_size': after[0],
                         'source_mtime_ns': after[1]}
    except (OSError, EOFError, ValueError, KeyError, pd.errors.ParserError) as exc:
        return result | {'status': 'pending', 'reason': 'main predictions not readable as a stable complete table',
                         'exception': repr(exc)}


def process_record(item, method):
    record_id = item['record_id']
    path = ROOT / item['source']
    directory = OUTPUT / record_id
    directory.mkdir(parents=True, exist_ok=True)
    signature = {'record_id': record_id, 'source_sha256': item['source_sha256'], **method}
    manifest = directory / 'sensitivity_config.json'
    required = [directory / name for name in ('metrics.csv', 'comparison.csv', 'fold_metrics.csv')]
    if manifest.exists() and all(file.exists() for file in required):
        if json.loads(manifest.read_text()) == signature:
            comparison = pd.read_csv(directory / 'comparison.csv')
            return item | {'status': 'complete', 'reused': True}, comparison
    before = file_stamp(path)
    predictions = pd.read_csv(path)
    if (before != file_stamp(path) or before != (item['source_size'], item['source_mtime_ns'])
            or sha256_file(path) != item['source_sha256']):
        raise RuntimeError(f'Main predictions changed after preflight: {record_id}')
    began = time.monotonic()
    _, comparison = analysis.summarize(predictions, directory,
                                       bootstrap=BOOTSTRAP_REPLICATES,
                                       cluster_seconds=CLUSTER_SECONDS)
    manifest.write_text(json.dumps(signature, indent=2))
    return item | {'status': 'complete', 'reused': False,
                   'seconds': time.monotonic() - began}, comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial', action='store_true',
                        help='process only the records with complete five-fold main predictions')
    args = parser.parse_args(argv)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(ROOT / 'audit' / 'metadata.csv')
    records = metadata.record_id.astype(str).tolist()
    if len(records) != EXPECTED_RECORDS or len(set(records)) != EXPECTED_RECORDS:
        raise RuntimeError('Expected exactly 29 distinct Stafford2009 records in the metadata catalogue')
    method = {'cluster_seconds': CLUSTER_SECONDS, 'bootstrap_replicates': BOOTSTRAP_REPLICATES,
              'protocol': analysis.PROTOCOL,
              'core_source_sha256': sha256_file(Path(analysis.__file__)),
              'sensitivity_source_sha256': sha256_file(Path(__file__))}
    inspected = [inspect_input(record_id) for record_id in records]
    status = {'started_utc': utc_now(), 'allow_partial': args.allow_partial,
              'expected_records': EXPECTED_RECORDS, 'method': method,
              'records': inspected, 'complete_records': 0}
    status_path = OUTPUT / 'run_status.json'
    ready = [item for item in inspected if item['status'] == 'ready']
    if len(ready) != EXPECTED_RECORDS and not args.allow_partial:
        status['status'] = 'not_started_incomplete_main_predictions'
        status['ready_records'] = len(ready)
        status['finished_utc'] = utc_now()
        status_path.write_text(json.dumps(status, indent=2))
        print(f'Not started: {len(ready)}/{EXPECTED_RECORDS} records have complete five-fold main predictions. '
              'Re-run when complete or use --allow-partial.', flush=True)
        return 2

    comparisons = []
    status['status'] = 'running'
    status_path.write_text(json.dumps(status, indent=2))
    with threadpool_limits(limits=1):
        for index, item in enumerate(status['records']):
            if item['status'] != 'ready':
                continue
            try:
                result, comparison = process_record(item, method)
                comparisons.append(comparison)
                status['records'][index] = result
                status['complete_records'] += 1
                print(f"CLUSTER240 {item['record_id']} complete "
                      f"({status['complete_records']}/{len(ready)})"
                      + (' reused' if result['reused'] else ''), flush=True)
            except Exception as exc:
                status['records'][index] = item | {'status': 'failed', 'exception': repr(exc)}
                print(f"CLUSTER240 {item['record_id']} failed: {exc!r}", flush=True)
            status_path.write_text(json.dumps(status, indent=2))
    combined = (pd.concat(comparisons, ignore_index=True) if comparisons else
                pd.DataFrame(columns=['record_id', 'run', 'duration_index', 'tau', 'J_ratio',
                                      'J_ratio_lo', 'J_ratio_hi']))
    combined.to_csv(OUTPUT / 'all_comparisons240.csv', index=False)
    failed = any(item['status'] in ('invalid', 'failed') for item in status['records'])
    status['status'] = ('failed' if failed else 'complete' if status['complete_records'] == EXPECTED_RECORDS
                        else 'partial')
    status['finished_utc'] = utc_now()
    status_path.write_text(json.dumps(status, indent=2))
    print(f"Cluster-240 sensitivity: {status['complete_records']}/{EXPECTED_RECORDS}; "
          f"status={status['status']}", flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
