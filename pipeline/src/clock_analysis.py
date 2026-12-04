#!/usr/bin/env python3
"""Calibrated elapsed-time estimators from counts and untimed spike labels.

Physical timestamps are used only for calibration windows, temporal separation,
and evaluation. The deployed predictor accepts counts or an untimed label list.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from features import EventFeatures
from prepared_solver import PreparedClockProblem

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / 'protocol.json').read_text())
CSV_COMPRESSION = {'method': 'gzip', 'compresslevel': 1}


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(name, seed):
    return (int(hashlib.sha256(name.encode()).hexdigest()[:12], 16) + seed) % 2**32


def read_record(record_id, tie_seed=None):
    path = ROOT / 'events' / (record_id + '.npz')
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    fs = float(data['sampling_frequency'])
    frame = np.rint(np.asarray(data['times']) * fs).astype(np.int64)
    labels = np.asarray(data['labels'], dtype=np.int32)
    seed = PROTOCOL['tie_seed'] if tie_seed is None else tie_seed
    rng = np.random.default_rng(stable_seed(record_id, seed))
    order = np.lexsort((rng.random(len(frame)), frame))
    frame, labels = frame[order], labels[order]
    return {
        'id': record_id, 'frame': frame, 'labels': labels, 'fs': fs,
        'stop': int(round(float(data['duration']) * fs)),
        'positions': np.asarray(data['positions']),
        'unit_names': np.asarray(data['unit_names']).astype(str),
        'source_sha256': digest_file(path), 'tie_seed': seed,
    }


def make_windows(record, delta=None):
    cfg = PROTOCOL
    delta = cfg['response_delta'] if delta is None else float(delta)
    fs, stop = record['fs'], record['stop']
    edges = np.linspace(0, stop, cfg['n_blocks'] + 1).astype(np.int64)
    guard = int(round(cfg['guard_seconds'] * fs))
    rng = np.random.default_rng(stable_seed(record['id'], cfg['window_seed']))
    rows = []
    for block in range(cfg['n_blocks']):
        lo, hi = edges[block] + guard, edges[block + 1] - guard
        if hi <= lo:
            raise ValueError('Recording too short for the prespecified guard')
        for j, tau in enumerate(cfg['durations']):
            center = int(round(tau * fs))
            lengths = [int(round(center * (1 - delta))), center,
                       int(round(center * (1 + delta)))]
            support = int(round(center * 1.2))
            if max(lengths) > support:
                raise ValueError('Response delta exceeds fixed window support')
            number = min(cfg['cap_per_block_per_duration'], (hi - lo) // support)
            if number < 2:
                raise ValueError('Too few windows at a requested duration')
            bounds = np.linspace(lo, hi, number + 1).astype(np.int64)
            for sample, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
                start = int(rng.integers(left, right - support + 1))
                for branch, length in zip((-1, 0, 1), lengths):
                    rows.append({
                        'block': block, 'duration_index': j, 'nominal_tau': tau,
                        'tau': length / fs, 'branch': branch,
                        'pair_id': f'{block}_{j}_{sample}',
                        'start_frame': start, 'end_frame': start + length,
                        'start_seconds': start / fs,
                    })
    windows = pd.DataFrame(rows)
    frame = record['frame']
    windows['event_start'] = np.searchsorted(frame, windows.start_frame, side='left')
    windows['event_stop'] = np.searchsorted(frame, windows.end_frame, side='left')
    windows['n_events'] = windows.event_stop - windows.event_start
    return windows


def get_features(record, windows, feature_map, shuffle=False, delta=None):
    delta = PROTOCOL['response_delta'] if delta is None else float(delta)
    key = f"tie{record['tie_seed']}_delta{delta:g}_shuffle{int(shuffle)}"
    directory = ROOT / 'cache' / record['id'] / key
    directory.mkdir(parents=True, exist_ok=True)
    signature = {
        'protocol': PROTOCOL, 'event_sha256': record['source_sha256'],
        'feature_source_sha256': digest_file(Path(__file__).with_name('features.py')),
        'windows_sha256': digest_bytes(windows[['start_frame', 'end_frame']].to_numpy(dtype='<i8').tobytes()),
        'tie_seed': record['tie_seed'], 'shuffle': bool(shuffle), 'delta': delta,
    }
    signature_hash = digest_bytes(json.dumps(signature, sort_keys=True).encode())
    metadata_path = directory / 'metadata.json'
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text())
        if old['signature_hash'] != signature_hash:
            raise RuntimeError(f'Feature cache configuration mismatch: {directory}')
        if (directory / 'counts.npz').exists() and (directory / 'ordered.npy').exists():
            return (sparse.load_npz(directory / 'counts.npz'),
                    np.load(directory / 'ordered.npy', mmap_mode='r'), signature_hash)
    count = np.zeros((len(windows), len(feature_map.count_names)), dtype=np.float32)
    ordered = np.zeros((len(windows), len(feature_map.order_names)), dtype=np.float32)
    rng = np.random.default_rng(stable_seed(record['id'], 17293))
    shuffle_keys = rng.random(len(record['labels'])) if shuffle else None
    began = time.monotonic()
    for row, (start, end) in enumerate(zip(windows.event_start, windows.event_stop)):
        if end > start:
            labels = record['labels'][start:end]
            if shuffle:
                labels = labels[np.argsort(shuffle_keys[start:end], kind='stable')]
            cf, of = feature_map.from_labels(labels)
            count[row], ordered[row] = cf, of
        if row and row % 10000 == 0:
            print(f"FEATURES {record['id']} {key} {row}/{len(windows)} {time.monotonic()-began:.1f}s", flush=True)
    count = sparse.csr_matrix(count)
    sparse.save_npz(directory / 'counts.npz', count)
    np.save(directory / 'ordered.npy', ordered)
    metadata_path.write_text(json.dumps(signature | {'signature_hash': signature_hash,
        'n_rows': len(windows), 'n_count_features': count.shape[1],
        'n_order_features': ordered.shape[1]}, indent=2))
    return count, ordered, signature_hash


def risk_metrics(prediction, meta):
    result = []
    for j, group in meta.groupby('duration_index'):
        values = prediction[meta.duration_index.to_numpy() == j]
        tau = float(group.tau.iloc[0])
        result.append({'duration_index': int(j), 'tau': tau, 'n': len(values),
                       'mean': float(values.mean()), 'variance': float(values.var(ddof=1)),
                       'mse': float(np.mean((values - tau)**2)),
                       'relative_bias': float(values.mean() / tau - 1),
                       'negative_fraction': float(np.mean(values < 0))})
    return result


def save_model(path, coef, intercept, feature_map, model, metadata):
    names = list(feature_map.count_names)
    if model == 'Sigma':
        names += list(feature_map.order_names)
    np.savez_compressed(path, coef=coef, intercept=intercept,
                        feature_names=np.asarray(names), model=model,
                        feature_metadata_json=json.dumps(feature_map.to_metadata()),
                        metadata_json=json.dumps(metadata))


def run_record(record_id, run='main', folds=None, tie_seed=None, shuffle=False,
               models=('N', 'Sigma')):
    began = time.monotonic()
    record = read_record(record_id, tie_seed=tie_seed)
    fmap = EventFeatures(record['positions'], record['unit_names'], seed=PROTOCOL['feature_seed'])
    windows = make_windows(record)
    xn, ordered, signature_hash = get_features(record, windows, fmap, shuffle=shuffle)
    directory = ROOT / 'results' / run / record_id
    modeldir = ROOT / 'models' / run / record_id
    directory.mkdir(parents=True, exist_ok=True)
    modeldir.mkdir(parents=True, exist_ok=True)
    cfg = {'protocol': PROTOCOL, 'record_id': record_id, 'run': run,
           'signature_hash': signature_hash, 'n_count_features': xn.shape[1],
           'n_order_features': ordered.shape[1], 'n_units': len(record['unit_names']),
           'shuffle': bool(shuffle), 'tie_seed': record['tie_seed']}
    if (directory / 'config.json').exists():
        old = json.loads((directory / 'config.json').read_text())
        if old != cfg:
            raise RuntimeError(f'Resume configuration mismatch: {directory}')
    (directory / 'config.json').write_text(json.dumps(cfg, indent=2))
    windows.to_csv(directory / 'windows.csv.gz', index=False, compression=CSV_COMPRESSION)
    center = windows.branch.to_numpy() == 0
    folds = range(PROTOCOL['n_blocks']) if folds is None else folds
    if 'Sigma' in models:
        xs = sparse.hstack((xn, sparse.csr_matrix(ordered)), format='csr', dtype=np.float32)
    all_predictions, all_selections, all_diagnostics = [], [], []
    for fold in folds:
        valblock = (fold + 1) % PROTOCOL['n_blocks']
        train = center & ~windows.block.isin([fold, valblock]).to_numpy()
        validation = center & (windows.block.to_numpy() == valblock)
        test = windows.block.to_numpy() == fold
        for model in models:
            checkpoint = directory / f'fold{fold}_{model}'
            pfile = Path(str(checkpoint) + '_predictions.csv.gz')
            jfile = Path(str(checkpoint) + '_fit.json')
            modelpath = modeldir / f'fold{fold}_{model}.npz'
            if pfile.exists() and jfile.exists() and modelpath.exists():
                fit = json.loads(jfile.read_text())
                all_predictions.append(pd.read_csv(pfile))
                all_selections.extend(fit['selection'])
                all_diagnostics.append(fit['diagnostics'])
                continue
            x = xn if model == 'N' else xs
            xt, xv = x[train].tocsr(), x[validation].tocsr()
            problem = PreparedClockProblem(xt, windows.loc[train, 'duration_index'].to_numpy(),
                                            windows.loc[train, 'tau'].to_numpy())
            trials, best = [], None
            for ridge in PROTOCOL['ridges']:
                coef, intercept, diagnostics = problem.solve(ridge)
                vpred = np.asarray(xv @ coef).ravel() + intercept
                vm = risk_metrics(vpred, windows.loc[validation])
                risk = float(np.mean([a['mse'] for a in vm]))
                trial = {'fold': fold, 'model': model, 'ridge': ridge,
                         'validation_mse': risk, 'validation_metrics': vm}
                trials.append(trial)
                if best is None or risk < best[0]:
                    best = (risk, coef, intercept, diagnostics, ridge)
            risk, coef, intercept, diagnostics, ridge = best
            pred = windows.loc[test].copy()
            pred['prediction'] = np.asarray(x[test] @ coef).ravel() + intercept
            pred['model'], pred['fold'], pred['selected_ridge'] = model, fold, ridge
            pred['record_id'], pred['run'] = record_id, run
            diagnostics = diagnostics | {'fold': fold, 'model': model,
                                         'selected_validation_mse': risk}
            metadata = cfg | {'fold': fold, 'validation_fold': valblock,
                              'fit_scope': 'training blocks only', 'diagnostics': diagnostics}
            save_model(modelpath, coef, intercept, fmap, model, metadata)
            pred.to_csv(pfile, index=False, compression=CSV_COMPRESSION)
            jfile.write_text(json.dumps({'selection': trials, 'diagnostics': diagnostics}, indent=2))
            all_predictions.append(pred)
            all_selections.extend(trials)
            all_diagnostics.append(diagnostics)
            print(f'FIT {record_id} {run} fold={fold} {model} ridge={ridge:g} '
                  f'valMSE={risk:.6g} elapsed={time.monotonic()-began:.1f}s', flush=True)
            del problem, xt, xv, best
            gc.collect()
    pred = pd.concat(all_predictions, ignore_index=True)
    if shuffle and 'N' not in models:
        original = pd.read_csv(ROOT / 'results' / 'main' / record_id / 'predictions.csv.gz')
        original = original[(original.model == 'N') & original.fold.isin(list(folds))].copy()
        original['run'] = run
        pred = pd.concat((original, pred), ignore_index=True)
    pred.to_csv(directory / 'predictions.csv.gz', index=False, compression=CSV_COMPRESSION)
    (directory / 'selection.json').write_text(json.dumps(all_selections, indent=2))
    (directory / 'solver_diagnostics.json').write_text(json.dumps(all_diagnostics, indent=2))
    return pred


def metrics_from_sums(sums, tau, span):
    """Leading shape arbitrary; last axes are model, branch, n/sum/sumsquare."""
    center = sums[..., 1, :]
    n, total, square = center[..., 0], center[..., 1], center[..., 2]
    mean = total / n
    variance = np.maximum((square - total * total / n) / (n - 1), 0.)
    slope = (sums[..., 2, 1] / sums[..., 2, 0] - sums[..., 0, 1] / sums[..., 0, 0]) / span
    with np.errstate(divide='ignore', invalid='ignore'):
        information = tau * tau * slope * slope / variance
    mse = square / n - 2 * tau * mean + tau * tau
    return mean, variance, slope, information, mse


def summarize(pred, directory, bootstrap=None, cluster_seconds=None):
    bootstrap = PROTOCOL['bootstrap_replicates'] if bootstrap is None else bootstrap
    cluster_seconds = PROTOCOL['bootstrap_block_seconds'] if cluster_seconds is None else cluster_seconds
    rng = np.random.default_rng(stable_seed(str(pred.record_id.iloc[0]), 932))
    metric_rows, comparison_rows, fold_rows = [], [], []
    for j, group in pred.groupby('duration_index'):
        gc0 = group[group.branch == 0]
        tau = float(gc0.tau.iloc[0])
        span = float(group.loc[group.branch == 1, 'tau'].iloc[0] - group.loc[group.branch == -1, 'tau'].iloc[0])
        group = group.copy()
        group['cluster'] = group.fold.astype(int) * 100000 + (group.start_seconds // cluster_seconds).astype(int)
        clusters = np.sort(group.cluster.unique())
        ci = {c: i for i, c in enumerate(clusters)}
        stats = np.zeros((len(clusters), 2, 3, 3))
        fold_of = np.empty(len(clusters), dtype=int)
        for (c, model, branch), chunk in group.groupby(['cluster', 'model', 'branch']):
            values = chunk.prediction.to_numpy()
            stats[ci[c], int(model == 'Sigma'), int(branch) + 1] = (len(values), values.sum(), values @ values)
            fold_of[ci[c]] = int(chunk.fold.iloc[0])
        totals = stats.sum(axis=0)
        mean, variance, slope, info, mse = metrics_from_sums(totals, tau, span)
        resampling_weights = np.zeros((bootstrap, len(clusters)))
        for fold in np.unique(fold_of):
            ids = np.flatnonzero(fold_of == fold)
            resampling_weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=bootstrap)
        bs = (resampling_weights @ stats.reshape(len(clusters), -1)).reshape(bootstrap, 2, 3, 3)
        bm, bv, br, bj, be = metrics_from_sums(bs, tau, span)
        record_id, run = str(group.record_id.iloc[0]), str(group.run.iloc[0])
        for mi, model in enumerate(('N', 'Sigma')):
            center = gc0[gc0.model == model]
            row = {'record_id': record_id, 'run': run, 'duration_index': int(j),
                   'tau': tau, 'model': model, 'n_test': len(center),
                   'n_clusters': len(clusters), 'n_folds': int(center.fold.nunique()),
                   'mean_prediction': mean[mi], 'relative_bias': mean[mi] / tau - 1,
                   'variance': variance[mi], 'sd': np.sqrt(variance[mi]),
                   'response_slope': slope[mi], 'J': info[mi], 'mse': mse[mi],
                   'inverse_variance': 1 / variance[mi], 'J_if_unit_response': tau*tau/variance[mi],
                   'negative_fraction': float(np.mean(center.prediction < 0)),
                   'empty_fraction': float(np.mean(center.n_events == 0)),
                   'mean_activity': float(center.n_events.mean()),
                   'J_over_activity': info[mi] / center.n_events.mean()}
            for key, values in [('J', bj[:, mi]), ('variance', bv[:, mi]),
                                ('response_slope', br[:, mi]), ('relative_bias', bm[:, mi] / tau - 1)]:
                finite = np.isfinite(values)
                row[key + '_bootstrap_valid'] = int(finite.sum())
                row[key + '_lo'], row[key + '_hi'] = np.quantile(values[finite], [.025, .975]) if finite.any() else [np.nan, np.nan]
            row['bootstrap_reliable'] = bool(row['J_bootstrap_valid'] >= .95 * bootstrap)
            row['response_identified'] = bool(row['response_slope_lo'] > 0 and row['bootstrap_reliable'])
            row['calibration_within_10percent'] = bool(abs(row['relative_bias']) <= .1)
            metric_rows.append(row)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = bj[:, 1] / bj[:, 0]
            vr = bv[:, 0] / bv[:, 1]
        finite = np.isfinite(ratio)
        ratio_ci = np.quantile(ratio[finite], [.025, .975]) if finite.any() else [np.nan, np.nan]
        vr_finite = np.isfinite(vr)
        vr_ci = np.quantile(vr[vr_finite], [.025, .975]) if vr_finite.any() else [np.nan, np.nan]
        comparison_rows.append({'record_id': record_id, 'run': run, 'duration_index': int(j),
            'tau': tau, 'J_N': info[0], 'J_Sigma': info[1], 'J_ratio': info[1] / info[0],
            'J_ratio_lo': ratio_ci[0], 'J_ratio_hi': ratio_ci[1],
            'variance_ratio': variance[0] / variance[1], 'variance_ratio_lo': vr_ci[0],
            'variance_ratio_hi': vr_ci[1], 'variance_reduction': 1 - variance[1]/variance[0],
            'mse_ratio': mse[0]/mse[1], 'N_bias': mean[0]/tau-1, 'Sigma_bias': mean[1]/tau-1,
            'N_slope': slope[0], 'Sigma_slope': slope[1], 'n_clusters': len(clusters),
            'bootstrap_valid': int(finite.sum()), 'bootstrap_total': bootstrap,
            'bootstrap_reliable': bool(finite.sum() >= .95 * bootstrap),
            'variance_ratio_bootstrap_valid': int(vr_finite.sum()),
            'empty_fraction': float(np.mean(gc0.loc[gc0.model == 'N', 'n_events'] == 0)),
            'both_responses_identified': bool(metric_rows[-2]['response_identified'] and metric_rows[-1]['response_identified']),
            'both_calibrated_10percent': bool(abs(mean[0]/tau-1)<=.1 and abs(mean[1]/tau-1)<=.1)})
        for (fold, model), chunk in group.groupby(['fold', 'model']):
            c = chunk[chunk.branch == 0]
            sl = (chunk.loc[chunk.branch == 1, 'prediction'].mean() - chunk.loc[chunk.branch == -1, 'prediction'].mean()) / span
            v = c.prediction.var(ddof=1)
            fold_rows.append({'record_id': record_id, 'run': run, 'fold': fold, 'model': model,
                'tau': tau, 'mean_prediction': c.prediction.mean(), 'relative_bias': c.prediction.mean()/tau-1,
                'variance': v, 'response_slope': sl, 'J': tau*tau*sl*sl/v, 'n_test': len(c)})
    directory = Path(directory)
    pd.DataFrame(metric_rows).to_csv(directory / 'metrics.csv', index=False)
    pd.DataFrame(comparison_rows).to_csv(directory / 'comparison.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(directory / 'fold_metrics.csv', index=False)
    return pd.DataFrame(metric_rows), pd.DataFrame(comparison_rows)


def fit_deployment_models(record_id):
    """Full-data calibrated clocks; assessment still uses out-of-fold predictions."""
    record = read_record(record_id)
    fmap = EventFeatures(record['positions'], record['unit_names'], seed=PROTOCOL['feature_seed'])
    windows = make_windows(record)
    xn, ordered, signature_hash = get_features(record, windows, fmap)
    center = windows.branch.to_numpy() == 0
    selection = pd.DataFrame(json.loads((ROOT / 'results' / 'main' / record_id / 'selection.json').read_text()))
    target = ROOT / 'models' / 'main' / record_id / 'full_data'
    target.mkdir(parents=True, exist_ok=True)
    for model in ('N', 'Sigma'):
        path = target / (model + '.npz')
        if path.exists():
            continue
        risks = selection[selection.model == model].groupby('ridge').validation_mse.mean()
        ridge = float(risks.idxmin())
        x = xn if model == 'N' else sparse.hstack((xn, sparse.csr_matrix(ordered)), format='csr')
        problem = PreparedClockProblem(x[center], windows.loc[center, 'duration_index'].to_numpy(), windows.loc[center, 'tau'].to_numpy())
        coef, intercept, diagnostics = problem.solve(ridge)
        save_model(path, coef, intercept, fmap, model, {
            'record_id': record_id, 'protocol': PROTOCOL, 'signature_hash': signature_hash,
            'fit_scope': 'full calibration data; not used to report predictive performance',
            'ridge_selection': 'minimum mean inner-validation MSE across five folds',
            'validation_risks': {str(k):float(v) for k,v in risks.items()},
            'diagnostics': diagnostics})
        del problem
        gc.collect()


def evaluate_fixed_control(record_id, delta=.2, tie_seed=None, run=None):
    """Evaluate the original held-out clocks under a changed measurement setting."""
    record = read_record(record_id, tie_seed=tie_seed)
    fmap = EventFeatures(record['positions'], record['unit_names'], seed=PROTOCOL['feature_seed'])
    windows = make_windows(record, delta=delta)
    xn, ordered, signature_hash = get_features(record, windows, fmap, delta=delta)
    xs = sparse.hstack((xn, sparse.csr_matrix(ordered)), format='csr')
    run = f'delta{delta:g}' if run is None else run
    directory = ROOT / 'results' / run / record_id
    directory.mkdir(parents=True, exist_ok=True)
    output=[]
    for fold in range(PROTOCOL['n_blocks']):
        sel = windows.block.to_numpy() == fold
        for model in ('N', 'Sigma'):
            with np.load(ROOT/'models'/'main'/record_id/f'fold{fold}_{model}.npz', allow_pickle=False) as z:
                x = xn if model == 'N' else xs
                p = windows.loc[sel].copy()
                p['prediction'] = np.asarray(x[sel] @ z['coef']).ravel() + float(z['intercept'])
                p['model'], p['fold'], p['record_id'], p['run'] = model, fold, record_id, run
                output.append(p)
    pred = pd.concat(output, ignore_index=True)
    pred.to_csv(directory/'predictions.csv.gz',index=False, compression=CSV_COMPRESSION)
    (directory/'config.json').write_text(json.dumps({
        'record_id': record_id, 'run': run, 'delta': delta,
        'tie_seed': record['tie_seed'], 'signature_hash': signature_hash,
        'models': 'original main-analysis held-out models; no refitting'}, indent=2))
    return summarize(pred,directory)


def evaluate_response_step(record_id, delta=.1):
    return evaluate_fixed_control(record_id, delta=delta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', required=True)
    p.add_argument('--run', default='main')
    p.add_argument('--folds', default='0,1,2,3,4')
    p.add_argument('--shuffle', action='store_true')
    p.add_argument('--tie-seed', type=int)
    p.add_argument('--deploy', action='store_true')
    p.add_argument('--delta-check', action='store_true')
    p.add_argument('--tie-check', action='store_true')
    p.add_argument('--threads', type=int, default=2)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        if args.tie_check:
            evaluate_fixed_control(args.record, tie_seed=PROTOCOL['tie_seed']+1, run='ties')
        elif args.delta_check:
            evaluate_response_step(args.record)
        elif args.deploy:
            fit_deployment_models(args.record)
        else:
            pred=run_record(args.record,run=args.run,folds=list(map(int,args.folds.split(','))),
                            tie_seed=args.tie_seed,shuffle=args.shuffle,
                            models=('Sigma',) if args.shuffle else ('N','Sigma'))
            _, comparison=summarize(pred,ROOT/'results'/args.run/args.record)
            print(comparison.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
