#!/usr/bin/env python3
"""Refit recurrence clocks with shared moments and exact count-block elimination.

All original count statistics, calibration windows, mean constraints, penalties,
validation selection, test folds and bootstrap calculations are retained. Only
linear algebra is shared across models. Original N/Sigma baselines are reapplied
from their saved coefficients, never refit.
"""
from __future__ import annotations
import argparse
import fcntl
import gc
import importlib.util
import json
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from shared_covariance import SharedMoments, SharedCountFactor, SubsetFactor

HERE = Path(__file__).resolve().parents[1]
Q_VALUES = (2, 3, 5, 9)
RECURRENCE_LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
VARIANTS = (
    'only_recurrence', 'only_recurrence_lags1to8', 'only_recurrence_lag1',
    'only_recurrence_lags16to1024', 'without_recurrence', 'count_augmented',
    'only_homogeneous_runs', 'only_interleaved_returns',
    'combine_homogeneous_runs+interleaved_returns',
    'only_recurrence_lag2', 'only_recurrence_lag4', 'only_recurrence_lag8',
    'only_recurrence_lags16to128', 'only_recurrence_lags256to1024',
)
RUN_VARIANTS = {'only_homogeneous_runs', 'only_interleaved_returns',
                'combine_homogeneous_runs+interleaved_returns'}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pipeline(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path / 'src'))
    return load_module('clock_analysis', path / 'src/clock_analysis.py')


def derived_statistics(record, windows, fmap, ordered, destination):
    """T_q and I_l with exactly the same float32 arithmetic as prior fits."""
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'run_order.npy').exists():
        return (np.load(destination / 'extra_count.npy'),
                np.load(destination / 'run_order.npy'))
    actual = np.zeros((len(windows), 4)); expected = np.zeros_like(actual)
    for i, (start, stop) in enumerate(zip(windows.event_start, windows.event_stop)):
        labels = record['labels'][int(start):int(stop)]; n = len(labels)
        if not n:
            continue
        lengths = np.diff(np.r_[0, 1 + np.flatnonzero(labels[1:] != labels[:-1]), n])
        counts = np.bincount(labels, minlength=len(fmap.unit_names))
        for j, q in enumerate(Q_VALUES):
            actual[i, j] = np.maximum(lengths - q + 1, 0).sum()
            if n >= q:
                c = counts[counts >= q]
                if len(c):
                    expected[i, j] = (n-q+1) * np.prod((c[:, None]-np.arange(q))/(n-np.arange(q)), axis=1).sum()
    centered = (actual - expected).astype(np.float32)
    ridx = [fmap.order_names.index(f'repeat_lag{lag}_excess') for lag in (1, 2, 4, 8)]
    np.testing.assert_allclose(centered[:, 0], ordered[:, ridx[0]], rtol=2e-6, atol=2e-5)
    centered[:, 0] = ordered[:, ridx[0]]
    interleaved = np.asarray(ordered[:, ridx[1:]], dtype=np.float32) - centered[:, 1:]
    seq = np.column_stack((centered, interleaved)).astype(np.float32)
    extra = expected[:, 1:].astype(np.float32)
    np.save(destination / 'extra_count.npy', extra)
    np.save(destination / 'run_order.npy', seq)
    np.save(destination / 'raw_homogeneous.npy', actual)
    np.save(destination / 'expected_homogeneous.npy', expected)
    return extra, seq


def design_matrix(xn, ordered, extra, seq, fmap):
    """Single master matrix; each model selects its exact original feature order."""
    nc, no = xn.shape[1], ordered.shape[1]
    count = np.arange(nc)
    rec = {lag: nc + fmap.order_names.index(f'repeat_lag{lag}_excess') for lag in RECURRENCE_LAGS}
    augmented = np.arange(nc + no, nc + no + 3)
    homogeneous = np.r_[rec[1], np.arange(nc + no + 3, nc + no + 6)]
    interleaved = np.arange(nc + no + 6, nc + no + 9)
    X = sparse.hstack((xn, sparse.csr_matrix(ordered), sparse.csr_matrix(extra),
                      sparse.csr_matrix(seq[:, 1:4]), sparse.csr_matrix(seq[:, 4:])),
                     format='csr', dtype=np.float32)
    names = (list(fmap.count_names) + list(fmap.order_names)
             + [f'perm_expected_homogeneous_q{q}' for q in Q_VALUES[1:]]
             + [f'homogeneous_q{q}_excess' for q in Q_VALUES[1:]]
             + [f'interleaved_return_lag{lag}_excess' for lag in (2, 4, 8)])
    columns = {
        'only_recurrence': np.r_[count, list(rec.values())],
        'only_recurrence_lags1to8': np.r_[count, [rec[x] for x in (1, 2, 4, 8)]],
        'only_recurrence_lags16to1024': np.r_[count, [rec[x] for x in RECURRENCE_LAGS[4:]]],
        'without_recurrence': np.r_[count, np.setdiff1d(np.arange(nc, nc + no), list(rec.values()))],
        'count_augmented': np.r_[count, augmented],
        'only_homogeneous_runs': np.r_[count, augmented, homogeneous],
        'only_interleaved_returns': np.r_[count, augmented, interleaved],
        'combine_homogeneous_runs+interleaved_returns': np.r_[count, augmented, homogeneous, interleaved],
        'only_recurrence_lags16to128': np.r_[count, [rec[x] for x in (16, 32, 64, 128)]],
        'only_recurrence_lags256to1024': np.r_[count, [rec[x] for x in (256, 512, 1024)]],
    }
    for lag in (1, 2, 4, 8):
        columns[f'only_recurrence_lag{lag}'] = np.r_[count, rec[lag]]
    for key in columns:
        columns[key] = columns[key].astype(int)
    feature_names = {}
    for variant, cols in columns.items():
        feature_names[variant] = [names[i] for i in cols]
        if variant in RUN_VARIANTS and rec[1] in cols:
            feature_names[variant][int(np.flatnonzero(cols == rec[1])[0])] = 'homogeneous_q2_excess'
    compact_extras = np.unique(np.r_[list(rec.values()), augmented, homogeneous, interleaved]).astype(int)
    return X, columns, feature_names, count, compact_extras


def fit_fold(ca, X, windows, columns, count, extras, variants, fold):
    began = time.monotonic()
    center = windows.branch.to_numpy() == 0
    validation_fold = (fold + 1) % ca.PROTOCOL['n_blocks']
    train = center & ~windows.block.isin([fold, validation_fold]).to_numpy()
    validation = center & (windows.block.to_numpy() == validation_fold)
    test = windows.block.to_numpy() == fold
    moments = SharedMoments(X[train], windows.loc[train, 'duration_index'], windows.loc[train, 'tau'])
    print(f'FOLD {fold} moments {moments.prepare_seconds:.2f}s active={len(moments.active)} ntrain={moments.ntrain}', flush=True)
    compact = [v for v in variants if v != 'without_recurrence']
    selected = {}; trials = {v: [] for v in variants}
    XV = X[validation]
    if compact:
        factor = SharedCountFactor(moments, count, extras)
        print(f'FOLD {fold} shared_count_factor {factor.prepare_seconds:.2f}s', flush=True)
        for ridge in ca.PROTOCOL['ridges']:
            factor.prepare_ridge(ridge)
            for variant in compact:
                coef, intercept, diag = factor.solve(columns[variant], ridge)
                global_coef = np.zeros(X.shape[1]); global_coef[columns[variant]] = coef
                vp = np.asarray(XV @ global_coef).ravel() + intercept
                vm = ca.risk_metrics(vp, windows.loc[validation])
                risk = float(np.mean([row['mse'] for row in vm]))
                trials[variant].append({'fold': fold, 'model': 'Sigma', 'variant': variant,
                                        'ridge': ridge, 'validation_mse': risk, 'validation_metrics': vm})
                if variant not in selected or risk < selected[variant]['risk']:
                    selected[variant] = {'risk': risk, 'coef': coef, 'intercept': intercept,
                                         'diagnostics': diag, 'ridge': ridge}
        del factor
        gc.collect()
    if 'without_recurrence' in variants:
        variant = 'without_recurrence'; factor = SubsetFactor(moments, columns[variant])
        print(f'FOLD {fold} large_subset_factor {factor.prepare_seconds:.2f}s', flush=True)
        for ridge in ca.PROTOCOL['ridges']:
            coef, intercept, diag = factor.solve(ridge)
            global_coef = np.zeros(X.shape[1]); global_coef[columns[variant]] = coef
            vm = ca.risk_metrics(np.asarray(XV @ global_coef).ravel() + intercept, windows.loc[validation])
            risk = float(np.mean([row['mse'] for row in vm]))
            trials[variant].append({'fold': fold, 'model': 'Sigma', 'variant': variant,
                                    'ridge': ridge, 'validation_mse': risk, 'validation_metrics': vm})
            if variant not in selected or risk < selected[variant]['risk']:
                selected[variant] = {'risk': risk, 'coef': coef, 'intercept': intercept,
                                     'diagnostics': diag, 'ridge': ridge}
        del factor
    del moments, XV
    gc.collect()
    XT = X[test]
    for variant, fit in selected.items():
        global_coef = np.zeros(X.shape[1]); global_coef[columns[variant]] = fit['coef']
        fit['prediction'] = np.asarray(XT @ global_coef).ravel() + fit['intercept']
        fit['trials'] = trials[variant]
        fit['diagnostics'] |= {'fold': fold, 'selected_validation_mse': fit['risk'],
                               'ridge': fit['ridge'], 'shared_fold_seconds': time.monotonic()-began}
    del XT
    print(f'FOLD {fold} completed {len(variants)} variants in {time.monotonic()-began:.2f}s', flush=True)
    return selected


def configuration(ca, variant, record_id, columns, feature_names, nc, signature):
    n_extra_count = 3 if variant == 'count_augmented' or variant in RUN_VARIANTS else 0
    return {'record_id': record_id, 'variant': variant, 'pipeline': str(ca.ROOT),
            'protocol': ca.PROTOCOL, 'feature_signature': signature,
            'all_original_count_features_retained': True,
            'n_original_count_features': nc, 'n_count_features': nc+n_extra_count,
            'n_added_order_features': len(columns)-nc-n_extra_count,
            'comparison_reference': 'augmented_count' if variant in RUN_VARIANTS else 'original_count',
            'master_columns': columns.tolist(), 'feature_names': feature_names,
            'method': 'Shared within-duration covariance; exact Schur complement of original count block.',
            'interpretation': 'Held-out predictiveness of specified feature subsets; correlated improvements are not additive causal contributions.'}


def write_fold(ca, output, record_id, variant, fold, fit, windows, cfg):
    destination = output / 'results' / variant / record_id
    modeldest = output / 'models' / variant / record_id
    destination.mkdir(parents=True, exist_ok=True); modeldest.mkdir(parents=True, exist_ok=True)
    frame = windows.loc[windows.block.eq(fold)].copy()
    frame['prediction'] = fit['prediction']; frame['model'] = 'Sigma'; frame['fold'] = fold
    frame['record_id'] = record_id; frame['run'] = variant; frame['selected_ridge'] = fit['ridge']
    # Per-fold checkpoints are compact arrays; one complete CSV is written at end.
    np.savez_compressed(modeldest / f'fold{fold}_Sigma.npz', coef=fit['coef'], intercept=fit['intercept'],
                        master_columns=np.asarray(cfg['master_columns']), feature_names=np.asarray(cfg['feature_names']),
                        metadata_json=json.dumps(cfg | {'fold': fold, 'diagnostics': fit['diagnostics']}))
    np.savez_compressed(destination / f'fold{fold}_prediction.npz', prediction=fit['prediction'], ridge=fit['ridge'])
    (destination / f'fold{fold}_fit.json').write_text(json.dumps({'trials': fit['trials'], 'diagnostics': fit['diagnostics']}, indent=2))
    return frame


def prediction_from_checkpoint(windows, output, record_id, variant, fold):
    destination = output / 'results' / variant / record_id
    with np.load(destination / f'fold{fold}_prediction.npz') as saved:
        frame = windows.loc[windows.block.eq(fold)].copy()
        frame['prediction'] = saved['prediction']; ridge = float(saved['ridge'])
    frame['model'] = 'Sigma'; frame['fold'] = fold; frame['record_id'] = record_id
    frame['run'] = variant; frame['selected_ridge'] = ridge
    return frame


def save_variant(ca, output, record_id, variant, windows, baseline, cfg):
    destination = output / 'results' / variant / record_id
    sigma = pd.concat([prediction_from_checkpoint(windows, output, record_id, variant, fold)
                       for fold in range(ca.PROTOCOL['n_blocks'])], ignore_index=True)
    n = baseline.loc[baseline.model.eq('N')].copy(); n['run'] = variant
    pred = pd.concat([n, sigma], ignore_index=True)
    pred.to_csv(destination / 'predictions.csv.gz', index=False, compression=ca.CSV_COMPRESSION)
    trials, diagnostics = [], []
    for fold in range(ca.PROTOCOL['n_blocks']):
        fit = json.loads((destination / f'fold{fold}_fit.json').read_text())
        trials.extend(fit['trials']); diagnostics.append(fit['diagnostics'])
    (destination / 'selection.json').write_text(json.dumps(trials, indent=2))
    (destination / 'solver_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    _, comparison = ca.summarize(pred, destination)
    comparison['variant'] = variant
    comparison['n_added_order_features'] = cfg['n_added_order_features']
    comparison['comparison_reference'] = cfg['comparison_reference']
    comparison.to_csv(destination / 'comparison.csv', index=False)
    (destination / 'complete.json').write_text(json.dumps({'completed': True, 'record_id': record_id, 'variant': variant}, indent=2))
    print(comparison.loc[np.isclose(comparison.tau, 8), ['variant', 'J_ratio', 'J_ratio_lo', 'J_ratio_hi', 'variance_reduction']].to_json(orient='records'), flush=True)
    return pred


def fit_control(ca, output, record_id, transform, seed, record, windows, fmap, xn, ordered, baseline):
    """Fit the full original order basis after a count-preserving transformation."""
    variant = f'only_{transform}_seed{seed}'
    destination = output / 'results' / variant / record_id
    if (destination / 'complete.json').exists():
        return
    controls = load_module('targeted_controls', HERE / 'src/targeted_controls.py')
    altered = controls.build_order_features(ca, record, windows, fmap, xn, ordered,
                                            transform, output, seed=seed)
    X = sparse.hstack((xn, sparse.csr_matrix(altered)), format='csr', dtype=np.float32)
    cfg = {'record_id': record_id, 'variant': variant, 'pipeline': str(ca.ROOT),
           'protocol': ca.PROTOCOL, 'all_original_count_features_retained': True,
           'n_original_count_features': xn.shape[1], 'n_count_features': xn.shape[1],
           'n_added_order_features': altered.shape[1], 'comparison_reference': 'original_count',
           'master_columns': list(range(X.shape[1])),
           'feature_names': list(fmap.count_names)+list(fmap.order_names),
           'transformation': transform, 'seed': seed,
           'method': 'Original PreparedClockProblem; all ridge values reselected within each fold.'}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'config.json').write_text(json.dumps(cfg, indent=2))
    center = windows.branch.to_numpy() == 0
    for fold in range(ca.PROTOCOL['n_blocks']):
        if (destination / f'fold{fold}_prediction.npz').exists():
            continue
        began = time.monotonic(); valfold = (fold+1) % ca.PROTOCOL['n_blocks']
        train = center & ~windows.block.isin([fold, valfold]).to_numpy()
        validation = center & windows.block.eq(valfold).to_numpy()
        test = windows.block.eq(fold).to_numpy()
        problem = ca.PreparedClockProblem(X[train], windows.loc[train, 'duration_index'], windows.loc[train, 'tau'])
        best = None; trials = []; XV = X[validation]
        for ridge in ca.PROTOCOL['ridges']:
            coef, intercept, diag = problem.solve(ridge)
            vm = ca.risk_metrics(np.asarray(XV @ coef).ravel()+intercept, windows.loc[validation])
            risk = float(np.mean([v['mse'] for v in vm]))
            trials.append({'fold': fold, 'model': 'Sigma', 'variant': variant,
                           'ridge': ridge, 'validation_mse': risk, 'validation_metrics': vm})
            if best is None or risk < best['risk']:
                best = {'risk': risk, 'coef': coef, 'intercept': intercept, 'ridge': ridge, 'diagnostics': diag}
        best['prediction'] = np.asarray(X[test] @ best['coef']).ravel()+best['intercept']
        best['trials'] = trials
        best['diagnostics'] |= {'fold': fold, 'selected_validation_mse': best['risk'], 'ridge': best['ridge']}
        write_fold(ca, output, record_id, variant, fold, best, windows, cfg)
        del problem, XV, best; gc.collect()
        print(f'CONTROL {record_id} {transform} fold={fold} {time.monotonic()-began:.2f}s', flush=True)
    save_variant(ca, output, record_id, variant, windows, baseline, cfg)
    del X, altered; gc.collect()


def previous_location(variant, record_id):
    prior = HERE.parent / 'pattern_analysis'
    if variant == 'count_augmented' or variant in RUN_VARIANTS:
        return prior / 'runlength/stafford', 'count' if variant == 'count_augmented' else variant
    if variant in {'only_recurrence', 'without_recurrence'}:
        return prior / 'stafford/ablation', variant
    return prior / 'stafford/recurrence', variant


def reuse_previous_results(output, record_id, variants):
    """Reuse completed identical fits from the earlier two-record analysis."""
    reused = []
    for variant in variants:
        previous, old_variant = previous_location(variant, record_id)
        source = previous / 'results' / old_variant / record_id
        destination = output / 'results' / variant / record_id
        if (destination / 'complete.json').exists() or not (source / 'complete.json').exists():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ('comparison.csv', 'metrics.csv', 'fold_metrics.csv',
                         'predictions.csv.gz', 'selection.json', 'solver_diagnostics.json', 'config.json'):
            shutil.copy2(source / filename, destination / filename)
        comparison = pd.read_csv(destination / 'comparison.csv')
        comparison['variant'] = variant
        comparison['comparison_reference'] = 'augmented_count' if variant in RUN_VARIANTS else 'original_count'
        comparison.to_csv(destination / 'comparison.csv', index=False)
        for fold in range(5):
            shutil.copy2(source / f'fold{fold}_fit.json', destination / f'fold{fold}_fit.json')
        modelsource = previous / 'models' / old_variant / record_id
        modeldest = output / 'models' / variant / record_id
        modeldest.mkdir(parents=True, exist_ok=True)
        for model in modelsource.glob('fold*_Sigma.npz'):
            shutil.copy2(model, modeldest / model.name)
        (destination / 'complete.json').write_text(json.dumps({
            'completed': True, 'record_id': record_id, 'variant': variant,
            'reused_identical_previous_fit': str(source),
            'numerical_equivalence_checks': str(output / 'solver_equivalence' / f'{record_id}.csv'),
        }, indent=2))
        reused.append(variant)
    print(json.dumps({'reused_previous_fits': record_id, 'variants': reused}), flush=True)
    return reused


def equivalence(ca, output, record_id, X, windows, columns, names, count, extras, variants, folds):
    checks = []
    for fold in folds:
        fits = fit_fold(ca, X, windows, columns, count, extras, variants, fold)
        for variant, fit in fits.items():
            prior, old_variant = previous_location(variant, record_id)
            location = prior / 'results' / old_variant / record_id
            old_fit = json.loads((location / f'fold{fold}_fit.json').read_text())
            old_risk = np.array([row['validation_mse'] for row in old_fit['trials']])
            new_risk = np.array([row['validation_mse'] for row in fit['trials']])
            with np.load(prior / 'models' / old_variant / record_id / f'fold{fold}_Sigma.npz') as model:
                assert list(model['feature_names'].astype(str)) == names[variant]
                old_coef = model['coef']; old_intercept = float(model['intercept'])
            oldpred = pd.read_csv(location / f'fold{fold}_Sigma_predictions.csv.gz')
            expected_windows = windows.loc[windows.block.eq(fold)]
            np.testing.assert_array_equal(oldpred[['start_frame', 'end_frame']], expected_windows[['start_frame', 'end_frame']])
            row = {'record_id': record_id, 'variant': variant, 'fold': fold,
                   'selected_ridge': fit['ridge'], 'original_selected_ridge': old_fit['diagnostics']['ridge'],
                   'maximum_validation_mse_difference': float(np.max(np.abs(old_risk-new_risk))),
                   'maximum_coefficient_difference': float(np.max(np.abs(old_coef-fit['coef']))),
                   'intercept_difference': float(abs(old_intercept-fit['intercept'])),
                   'maximum_prediction_difference': float(np.max(np.abs(oldpred.prediction.to_numpy()-fit['prediction'])))}
            np.testing.assert_allclose(new_risk, old_risk, rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(fit['coef'], old_coef, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(fit['prediction'], oldpred.prediction, rtol=1e-7, atol=1e-7)
            assert fit['ridge'] == old_fit['diagnostics']['ridge']
            checks.append(row)
            print(json.dumps(row), flush=True)
    destination = output / 'solver_equivalence'; destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(destination / f'{record_id}.csv', index=False)
    return checks


def run_record(ca, output, record_id, variants, check_existing=False, check_folds=(0, 4), drop_cache=False,
               reuse_previous=False, controls=(), control_seed=20261204):
    began = time.monotonic(); output = Path(output).resolve()
    print(f'RECORD {record_id}', flush=True)
    if reuse_previous and not check_existing:
        reuse_previous_results(output, record_id, variants)
    record = ca.read_record(record_id)
    fmap = ca.EventFeatures(record['positions'], record['unit_names'], seed=ca.PROTOCOL['feature_seed'])
    windows = ca.make_windows(record)
    xn, ordered, signature = ca.get_features(record, windows, fmap)
    print(f'FEATURES loaded {len(windows)} windows {xn.shape[1]} count {ordered.shape[1]} order in {time.monotonic()-began:.2f}s', flush=True)
    extra, seq = derived_statistics(record, windows, fmap, ordered, output / 'derived_features' / record_id)
    X, columns, names, count, extras = design_matrix(xn, ordered, extra, seq, fmap)
    if check_existing:
        equivalence(ca, output, record_id, X, windows, columns, names, count, extras, variants, check_folds)
    else:
        recover = load_module('recover_original', HERE / 'recover_original.py')
        baseline = recover.reconstruct_baseline(ca, record_id, windows, xn, ordered, fmap)
        full = output / 'results/full' / record_id; full.mkdir(parents=True, exist_ok=True)
        for filename in ('comparison.csv', 'metrics.csv', 'fold_metrics.csv', 'baseline_checks.csv', 'complete.json'):
            shutil.copy2(HERE / 'reconstructed_baseline' / record_id / filename, full / filename)
        remaining = [v for v in variants if not (output / 'results' / v / record_id / 'complete.json').exists()]
        configs = {}
        for variant in remaining:
            cfg = configuration(ca, variant, record_id, columns[variant], names[variant], len(count), signature)
            destination = output / 'results' / variant / record_id; destination.mkdir(parents=True, exist_ok=True)
            (destination / 'config.json').write_text(json.dumps(cfg, indent=2)); configs[variant] = cfg
        for fold in range(ca.PROTOCOL['n_blocks']):
            needed = [v for v in remaining if not (output / 'results' / v / record_id / f'fold{fold}_prediction.npz').exists()]
            if not needed:
                continue
            fits = fit_fold(ca, X, windows, columns, count, extras, needed, fold)
            for variant, fit in fits.items():
                write_fold(ca, output, record_id, variant, fold, fit, windows, configs[variant])
            del fits; gc.collect()
        if 'count_augmented' in remaining:
            aug = save_variant(ca, output, record_id, 'count_augmented', windows, baseline, configs['count_augmented'])
        elif any(v in RUN_VARIANTS for v in remaining):
            aug = pd.read_csv(output / 'results/count_augmented' / record_id / 'predictions.csv.gz')
        else:
            aug = None
        if aug is not None:
            aug = aug.loc[aug.model.eq('Sigma')].copy(); aug['model'] = 'N'
        for variant in remaining:
            if variant != 'count_augmented':
                save_variant(ca, output, record_id, variant, windows,
                             aug if variant in RUN_VARIANTS else baseline, configs[variant])
        del X; X = None; gc.collect()
        for transform in controls:
            fit_control(ca, output, record_id, transform, control_seed, record, windows, fmap, xn, ordered, baseline)
        status = output / 'record_status'; status.mkdir(parents=True, exist_ok=True)
        (status / f'{record_id}.json').write_text(json.dumps({'record_id': record_id,
            'elapsed_seconds': time.monotonic()-began, 'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            'variants': variants, 'controls': list(controls), 'completed': True}, indent=2))
    del X, xn, ordered, extra, seq, record; gc.collect()
    if drop_cache:
        shutil.rmtree(ca.ROOT / 'cache' / record_id, ignore_errors=True)
        for transform in controls:
            (output / 'controls_features' / transform / record_id / 'ordered.npy').unlink(missing_ok=True)
    print(json.dumps({'record_done': record_id, 'elapsed_seconds': time.monotonic()-began,
                      'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline', type=Path, default=HERE / 'pipeline')
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--records', nargs='+', required=True)
    parser.add_argument('--variants', default=','.join(VARIANTS))
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--check-existing', action='store_true')
    parser.add_argument('--check-folds', type=int, nargs='+', default=[0, 4])
    parser.add_argument('--drop-cache', action='store_true')
    parser.add_argument('--reuse-previous', action='store_true', help='Reuse completed identical models from the earlier two-record study.')
    parser.add_argument('--controls', nargs='*', default=[], choices=['run_packets', 'within16'])
    parser.add_argument('--control-seed', type=int, default=20261204)
    args = parser.parse_args()
    variants = args.variants.split(',')
    if not args.check_existing and any(v in RUN_VARIANTS for v in variants) and 'count_augmented' not in variants:
        variants = ['count_augmented'] + variants
    if set(variants) - set(VARIANTS):
        parser.error(f'Unknown variants: {set(variants)-set(VARIANTS)}')
    ca = load_pipeline(args.pipeline)
    with threadpool_limits(limits=args.threads):
        for record_id in args.records:
            locks = args.output / 'runtime_locks'; locks.mkdir(parents=True, exist_ok=True)
            with open(locks / f'{record_id}.lock', 'a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                required = ['full'] + variants + [f'only_{x}_seed{args.control_seed}' for x in args.controls]
                already_complete = all((args.output / 'results' / v / record_id / 'complete.json').exists()
                                       for v in required)
                if already_complete and not args.check_existing:
                    print(json.dumps({'skipped_complete_record': record_id}), flush=True)
                    continue
                run_record(ca, args.output, record_id, variants, args.check_existing, args.check_folds,
                           args.drop_cache, args.reuse_previous, args.controls, args.control_seed)

if __name__ == '__main__':
    main()
