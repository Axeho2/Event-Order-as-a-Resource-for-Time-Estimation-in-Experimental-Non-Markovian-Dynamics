#!/usr/bin/env python3
"""Small independent checks of clock mathematics and temporal isolation.

Uses only synthetic data, writes summary CSVs to a temporary directory, and does
not fit or modify experimental models. Run from any directory with Python.
"""
from __future__ import annotations

import itertools
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import clock_analysis as analysis
from features import EventFeatures
from prepared_solver import PreparedClockProblem


def check_features():
    fmap = EventFeatures(np.array([[0., 0.], [1., 0.], [0., 1.]]))
    labels = np.array([0, 0, 1, 2], dtype=int)
    sequences = np.array(sorted(set(itertools.permutations(labels))))
    counts, ordered = zip(*(fmap.from_labels(s) for s in sequences))
    assert np.array_equal(np.stack(counts), np.tile(counts[0], (len(sequences), 1)))
    assert np.max(np.abs(np.mean(ordered, axis=0))) < 1e-14
    assert np.array_equal(fmap.from_counts(np.bincount(labels, minlength=3)), counts[0])
    restored = EventFeatures.from_metadata(fmap.to_metadata())
    assert all(np.array_equal(a, b) for a, b in
               zip(fmap.from_labels(labels), restored.from_labels(labels)))
    empty_n, empty_order = fmap.from_labels(np.array([], dtype=int))
    assert not np.any(empty_n) and not np.any(empty_order)
    print('PASS: count invariance; exact permutation centering; saved-map roundtrip; empty features')


def check_windows():
    fs = 20000.
    record = {'id': 'audit_synthetic', 'fs': fs, 'stop': int(3600 * fs),
              'frame': np.array([int(150 * fs), int(150 * fs) + 1,
                                 int(2200 * fs)], dtype=np.int64)}
    windows = analysis.make_windows(record)
    alternate = analysis.make_windows(record, delta=.1)
    assert np.array_equal(windows.start_frame, alternate.start_frame)
    assert np.array_equal(windows.loc[windows.branch == 0, 'end_frame'],
                          alternate.loc[alternate.branch == 0, 'end_frame'])
    cfg = analysis.PROTOCOL
    edges = np.linspace(0, record['stop'], cfg['n_blocks'] + 1).astype(np.int64)
    guard = int(round(cfg['guard_seconds'] * fs))
    for block, group in windows.groupby('block'):
        assert group.start_frame.min() >= edges[block] + guard
        assert group.end_frame.max() <= edges[block + 1] - guard
        for _, sub in group[group.branch == 1].groupby('duration_index'):
            sub = sub.sort_values('start_frame')
            assert np.all(sub.start_frame.to_numpy()[1:] >= sub.end_frame.to_numpy()[:-1])
    for block in range(cfg['n_blocks'] - 1):
        gap = (windows.loc[windows.block == block + 1, 'start_frame'].min()
               - windows.loc[windows.block == block, 'end_frame'].max())
        assert gap >= 2 * guard
    assert (windows.n_events == 0).any()
    print(f'PASS: {len(windows)} window rows; branch containment; role separation; fixed response anchors')


def check_calibration():
    rng = np.random.default_rng(911)
    groups = np.repeat(np.arange(3), 80)
    taus = np.array([.5, 1., 2.])[groups]
    design = rng.normal(size=(len(groups), 7))
    design[:, :3] += np.column_stack((taus, taus**2, taus**3))
    problem = PreparedClockProblem(design, groups, taus)
    ridge = .3
    coef, intercept, diagnostic = problem.solve(ridge)

    # An independently constructed full KKT system provides the reference;
    # this does not call the implementation's Schur-complement solver.
    standardized = design[:, problem.active] / problem.scale
    centered = standardized.copy()
    for group in range(3):
        centered[groups == group] -= problem.means[group]
    hessian = (centered.T @ (centered * problem.weights[:, None])
               + ridge * np.eye(len(problem.active)))
    constraints, targets = problem.D, problem.dtarget
    kkt = np.block([[hessian, constraints.T],
                    [constraints, np.zeros((len(targets), len(targets)))]])
    reference = np.linalg.solve(kkt, np.r_[np.zeros(len(problem.active)), targets])
    assert np.max(np.abs(reference[:len(problem.active)]
                         - coef[problem.active] * problem.scale)) < 1e-10
    for group in range(3):
        assert abs((intercept + design[groups == group] @ coef).mean()
                   - taus[groups == group][0]) < 1e-10
    print('PASS: independent KKT solution and exact calibration; residual',
          diagnostic['constraint_max_abs_error'])


def synthetic_predictions():
    rows = []
    for fold in range(5):
        for sample in range(12):
            residual = (-1 if sample % 2 == 0 else 1) * (1 + .05 * (sample // 2))
            for model, amplitude in [('N', 1.), ('Sigma', .5)]:
                for branch in [-1, 0, 1]:
                    tau = 2 * (1 + .2 * branch)
                    rows.append({'record_id': 'synthetic', 'run': 'audit',
                                 'duration_index': 0, 'tau': tau, 'fold': fold,
                                 'start_seconds': fold * 720 + 60 + sample * 40,
                                 'branch': branch, 'prediction': tau + amplitude * residual,
                                 'model': model, 'n_events': 8,
                                 'pair_id': f'{fold}_{sample}'})
    return pd.DataFrame(rows)


def check_summary():
    predictions = synthetic_predictions()
    with tempfile.TemporaryDirectory() as directory:
        metrics, comparison = analysis.summarize(predictions, Path(directory),
                                                 bootstrap=100, cluster_seconds=120)
    for _, row in metrics.iterrows():
        data = predictions[predictions.model == row.model]
        center = data[data.branch == 0]
        assert np.isclose(row.variance, center.prediction.var(ddof=1))
        assert np.isclose(row.response_slope, 1.)
        assert np.isclose(row.J, 4 / center.prediction.var(ddof=1))
        assert np.isclose(row.mse, np.mean((center.prediction - 2.)**2))
    # The same residual underlies both clocks and all three horizon branches.
    # Halving it makes every paired bootstrap realization's J ratio exactly four.
    assert np.allclose(comparison.J_ratio, 4.)
    assert np.allclose(comparison.J_ratio_lo, 4.)
    assert np.allclose(comparison.J_ratio_hi, 4.)
    assert np.allclose(comparison.variance_ratio, 4.)
    print('PASS: summary axes and paired bootstrap; expected J ratio and interval exactly four')

    # Regression: before the finite-variance-ratio guard, this case raised an
    # IndexError in np.quantile on the empty collection of valid bootstrap ratios.
    predictions['prediction'] = 1.
    predictions['n_events'] = 0
    with tempfile.TemporaryDirectory() as directory, np.errstate(divide='ignore', invalid='ignore'):
        metrics, comparison = analysis.summarize(predictions, Path(directory),
                                                 bootstrap=5, cluster_seconds=120)
    assert (metrics.empty_fraction == 1.).all()
    assert not metrics.response_identified.any()
    assert not comparison.bootstrap_reliable.any()
    assert (comparison.bootstrap_valid == 0).all()
    assert comparison.J_ratio.isna().all()
    assert comparison.variance_ratio_lo.isna().all()
    print('PASS: all-empty/constant regression reports undefined information without crashing')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        check_features()
        check_windows()
        check_calibration()
        check_summary()
    print('All independent numerical checks passed.')
