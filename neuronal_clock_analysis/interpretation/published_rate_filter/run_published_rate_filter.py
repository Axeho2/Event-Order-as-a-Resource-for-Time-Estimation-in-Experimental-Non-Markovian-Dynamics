#!/usr/bin/env python3
"""Focused QC: apply the published 0.1--15 Hz electrode rate criterion.

The original clock implementation, features, folds, durations, and ridge grid
are reused without modification. All outputs and caches remain isolated here.
The fixed electrode mask uses the entire recording's mean rate, including its
held-out blocks. This is an explicit record-level preprocessing convention,
not a threshold selected by performance and not a training-only fitted mask.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

QC_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = QC_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT/'src'))
import clock_analysis as analysis

ORIGINAL_LOAD_RECORD = analysis.load_record
analysis.ROOT = QC_ROOT


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_rate_filtered_record(path, tie_seed=20261126):
    record = ORIGINAL_LOAD_RECORD(path, tie_seed=tie_seed)
    duration = (record.stop-record.start)/record.fs
    counts = np.bincount(record.channel, minlength=4096)
    rates = counts/duration
    retained = (rates >= .1) & (rates <= 15.)
    keep_event = retained[record.channel]
    reason = np.where(rates < .1, 'below_0.1_Hz',
                      np.where(rates > 15., 'above_15_Hz', 'retained'))
    channel = np.arange(4096)
    manifest_dir = QC_ROOT/'masks'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(record.name).parent.name+'_'+Path(record.name).stem
    mask = pd.DataFrame({
        'channel_zero_based': channel,
        'electrode_name': [f'Ch{x//64+1:02d}_{x%64+1:02d}' for x in channel],
        'event_count': counts,
        'record_duration_seconds': duration,
        'mean_rate_Hz': rates,
        'retained': retained,
        'decision': reason,
    })
    csv_path = manifest_dir/f'{stem}_channel_mask.csv'
    mask.to_csv(csv_path, index=False)
    summary = {
        'record': record.name,
        'source': 'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005672',
        'criterion': 'retain electrode iff 0.1 <= full_record_event_count / duration_seconds <= 15',
        'preprocessing_convention': 'fixed published criterion, applied once to the full recording including held-out temporal blocks; not selected using clock performance',
        'record_duration_seconds': duration,
        'sampling_frequency_Hz': record.fs,
        'start_frame': record.start,
        'stop_frame': record.stop,
        'source_file_sha256': sha256(path),
        'channel_mask_sha256': sha256(csv_path),
        'n_channels_total': len(counts),
        'n_channels_active_before': int(np.count_nonzero(counts)),
        'n_channels_retained': int(retained.sum()),
        'n_channels_below_0_1_Hz': int(np.count_nonzero(rates < .1)),
        'n_channels_above_15_Hz': int(np.count_nonzero(rates > 15.)),
        'events_before': len(record.frame),
        'events_retained': int(keep_event.sum()),
        'events_below_0_1_Hz': int(counts[rates < .1].sum()),
        'events_above_15_Hz': int(counts[rates > 15.].sum()),
        'retained_event_fraction': float(keep_event.mean()),
        'tie_seed': tie_seed,
        'within_frame_order': 'original record-wide tie randomization, then electrode filtering; relative order of retained events is unchanged',
        'implementation_sha256': {
            name: sha256(PROJECT_ROOT/'src'/name)
            for name in ('clock_analysis.py', 'prepared_solver.py')
        },
    }
    (manifest_dir/f'{stem}_manifest.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('FILTER '+json.dumps(summary), flush=True)
    return replace(record, frame=record.frame[keep_event], channel=record.channel[keep_event])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=('basal', 'BIC'), required=True)
    parser.add_argument('--bootstrap', type=int, default=500)
    args = parser.parse_args()
    raw_link = QC_ROOT/'raw'
    if not raw_link.exists():
        try:
            raw_link.symlink_to(PROJECT_ROOT/'raw', target_is_directory=True)
        except FileExistsError:
            pass
    if raw_link.resolve() != (PROJECT_ROOT/'raw').resolve():
        raise RuntimeError('QC raw link points to unexpected location')
    label = f'd2_{args.condition}_published_rate_filter'
    analysis.load_record = load_rate_filtered_record
    with analysis.analysis_lock(label), threadpool_limits(limits=2):
        predictions = analysis.run_record(
            QC_ROOT/'raw'/'BIC_recordings'/f'd2_{args.condition}.mat', label,
            folds=(0, 1, 2, 3, 4), tie_seed=20261126, shuffle=False,
            guard=9., cap=1200, delta=.2, ridges=analysis.RIDGES,
            log_counts=False,
        )
        metrics, comparison = analysis.summarize_predictions(
            predictions, QC_ROOT/'results'/label, bootstrap=args.bootstrap,
        )
    config_path = QC_ROOT/'results'/label/'config.json'
    config = json.loads(config_path.read_text())
    config.update({
        'preprocessing': 'published full-record electrode mean-rate filter [0.1, 15] Hz',
        'mask_manifest': f'masks/BIC_recordings_d2_{args.condition}_manifest.json',
        'bootstrap_replicates': args.bootstrap,
        'qc_only': True,
    })
    config_path.write_text(json.dumps(config, indent=2)+'\n')
    print('FINAL_METRICS', flush=True)
    print(metrics.to_string(index=False), flush=True)
    print('FINAL_COMPARISON', flush=True)
    print(comparison.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
