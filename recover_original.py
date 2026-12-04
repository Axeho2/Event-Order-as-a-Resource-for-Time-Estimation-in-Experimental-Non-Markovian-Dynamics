#!/usr/bin/env python3
"""Recover the original 29-record Stafford pipeline and saved clock baselines.

Recovery exports canonical events but does not refit clocks. The reconstruction
function accepts features already built by a per-record analysis worker.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / 'pipeline'
PREFIX = 'PRE_experimental_data/stafford2009_clock_analysis/'
COMMIT = 'a1be18b93979fa2861c8e206472b57500bb7fb92'
SOURCE_FILES = {
    'clock_analysis.py', 'features.py', 'prepared_solver.py',
    'prepare_data.py', 'predict_clock.py',
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recover():
    """Recreate canonical event arrays from the included original HDF5 files."""
    import subprocess
    subprocess.run([sys.executable, str(PIPELINE / 'src/prepare_data.py')], check=True)
    return pd.read_csv(HERE / 'cohort_manifest.csv')


def reconstruct_baseline(ca, record_id, windows, xn, ordered, fmap):
    """Reapply saved fold models, compare original metrics, return predictions.

    Features and windows are supplied by the worker, so this never creates a
    second feature cache or optimizes any baseline coefficients.
    """
    directory = ca.ROOT / 'results/main' / record_id
    prediction_file = directory / 'predictions.csv.gz'
    windows.to_csv(directory / 'windows.csv.gz', index=False, compression=ca.CSV_COMPRESSION)
    if prediction_file.exists():
        predictions = pd.read_csv(prediction_file)
    else:
        sequence = sparse.hstack((xn, sparse.csr_matrix(ordered)), format='csr', dtype=np.float32)
        pieces = []
        for fold in range(ca.PROTOCOL['n_blocks']):
            selected = windows.block.to_numpy() == fold
            for model, features in (('N', xn), ('Sigma', sequence)):
                filename = ca.ROOT / 'models/main' / record_id / f'fold{fold}_{model}.npz'
                with np.load(filename, allow_pickle=False) as saved:
                    expected_names = list(fmap.count_names) + (list(fmap.order_names) if model == 'Sigma' else [])
                    assert list(saved['feature_names'].astype(str)) == expected_names
                    assert len(saved['coef']) == features.shape[1]
                    frame = windows.loc[selected].copy()
                    frame['prediction'] = np.asarray(features[selected] @ saved['coef']).ravel() + float(saved['intercept'])
                frame['model'], frame['fold'] = model, fold
                frame['record_id'], frame['run'] = record_id, 'main'
                pieces.append(frame)
        predictions = pd.concat(pieces, ignore_index=True)
        predictions.to_csv(prediction_file, index=False, compression=ca.CSV_COMPRESSION)
        del sequence, pieces
        gc.collect()

    expected = windows.sort_values(['block', 'duration_index', 'pair_id', 'branch'])
    for model in ('N', 'Sigma'):
        actual = predictions.loc[predictions.model.eq(model)].sort_values(['fold', 'duration_index', 'pair_id', 'branch'])
        np.testing.assert_array_equal(actual[['start_frame', 'end_frame']].to_numpy(),
                                      expected[['start_frame', 'end_frame']].to_numpy())
    output = HERE / 'reconstructed_baseline' / record_id
    output.mkdir(parents=True, exist_ok=True)
    metrics, comparison = ca.summarize(predictions, output)
    original_comparison = pd.read_csv(directory / 'comparison.csv').sort_values('tau')
    comparison = comparison.sort_values('tau')
    original_metrics = pd.read_csv(directory / 'metrics.csv').sort_values(['model', 'tau'])
    metrics = metrics.sort_values(['model', 'tau'])
    rows = []
    for category, actual, original, columns in (
        ('comparison', comparison, original_comparison,
         ['J_N', 'J_Sigma', 'J_ratio', 'J_ratio_lo', 'J_ratio_hi', 'variance_ratio',
          'variance_reduction', 'N_bias', 'Sigma_bias', 'N_slope', 'Sigma_slope']),
        ('metrics', metrics, original_metrics,
         ['mean_prediction', 'variance', 'response_slope', 'J', 'relative_bias']),
    ):
        for column in columns:
            a, b = actual[column].to_numpy(), original[column].to_numpy()
            error = float(np.max(np.abs(a - b)))
            agrees = bool(np.allclose(a, b, rtol=1e-8, atol=1e-8, equal_nan=True))
            rows.append({'record_id': record_id, 'table': category, 'quantity': column,
                         'maximum_absolute_difference': error, 'matches_original': agrees})
            if not agrees:
                raise RuntimeError(f'Original baseline differs: {record_id}, {category}.{column}, max error {error}')
    checks = pd.DataFrame(rows)
    checks.to_csv(output / 'baseline_checks.csv', index=False)
    (output / 'complete.json').write_text(json.dumps({
        'record_id': record_id, 'all_metrics_match_original': True,
        'maximum_absolute_difference': float(checks.maximum_absolute_difference.max()),
        'baseline_coefficients_refit': False,
    }, indent=2) + '\n')
    print(json.dumps({'baseline_reconstructed': record_id,
                      'maximum_difference': float(checks.maximum_absolute_difference.max())}), flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reconstruct', nargs='*', metavar='RECORD',
                        help='Reconstruct only these baselines; omitted means inputs only, empty means all 29.')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--clean-cache', action='store_true')
    args = parser.parse_args()
    manifest = recover()
    if args.reconstruct is None:
        return
    sys.path.insert(0, str(PIPELINE / 'src'))
    ca = load_module('clock_analysis', PIPELINE / 'src/clock_analysis.py')
    with threadpool_limits(limits=args.threads):
        for record_id in (args.reconstruct or manifest.record_id.tolist()):
            record = ca.read_record(record_id)
            fmap = ca.EventFeatures(record['positions'], record['unit_names'], seed=ca.PROTOCOL['feature_seed'])
            windows = ca.make_windows(record)
            xn, ordered, _ = ca.get_features(record, windows, fmap)
            reconstruct_baseline(ca, record_id, windows, xn, ordered, fmap)
            del record, fmap, windows, xn, ordered
            gc.collect()
            if args.clean_cache:
                shutil.rmtree(PIPELINE / 'cache' / record_id, ignore_errors=True)


if __name__ == '__main__':
    main()
