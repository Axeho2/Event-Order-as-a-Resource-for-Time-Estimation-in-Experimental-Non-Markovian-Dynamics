#!/usr/bin/env python3
"""Robustness controls for already fitted fixed-duration neuronal clocks.

delta01: evaluate the SAME main clocks with a smaller response interval and
         identical center windows; no model is refitted.
tie2:    change only unresolved within-frame order, refit Sigma at its fixed
         main-analysis penalty, and reuse the main N clock.
shuffled: uniformly permute each window conditional on its counts, refit Sigma
         on the full main penalty grid, and reuse the main N clock.

All fitting and validation use center windows only. Physical timestamps are
used only for window construction, splitting, and evaluation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

import clock_analysis as ca
from prepared_solver import PreparedClockProblem


def atomic_json(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def atomic_predictions(path, frame):
    temporary = path.with_name(path.name+'.tmp')
    frame.to_csv(temporary, index=False, compression='gzip')
    temporary.replace(path)


def read_clock(path: Path, expected_names):
    """Load a fixed clock in the original, unstandardized feature coordinates."""
    with np.load(path, allow_pickle=False) as data:
        names = data['feature_names'].astype(str).tolist()
        if names != list(expected_names):
            raise ValueError(f'Feature definition/order differs from saved model: {path}')
        metadata = json.loads(str(data['metadata'].item()))
        clock = ca.CalibratedClock(float(metadata['ridge']))
        clock.coef = data['coef'].copy()
        clock.intercept = float(data['intercept'])
        clock.diagnostics = metadata.copy()
    return clock, metadata


def matched_main_rows(main_predictions, windows, fold, model):
    """Align a main prediction table to current windows and verify their identity."""
    source = main_predictions.loc[(main_predictions.fold == fold) &
                                  (main_predictions.model == model)]
    if source.duplicated(['pair_id', 'branch']).any():
        raise ValueError('Main prediction table contains duplicated window keys')
    lookup = source.set_index(['pair_id', 'branch'])
    key = pd.MultiIndex.from_frame(windows[['pair_id', 'branch']])
    aligned = lookup.loc[key].reset_index()
    for field in ('block', 'duration_index', 'start_frame', 'end_frame'):
        if not np.array_equal(aligned[field].to_numpy(), windows[field].to_numpy()):
            raise ValueError(f'Control and main windows differ in {field}')
    if not np.allclose(aligned.tau.to_numpy(), windows.tau.to_numpy(), rtol=0, atol=1e-12):
        raise ValueError('Control and main windows differ in physical duration')
    return aligned


def run_control(main_label: str, control: str, label: str | None = None,
                folds=None, tie_seed: int = 20261127, bootstrap: int = 1500,
                bootstrap_seed: int = 932):
    began = time.monotonic()
    main_dir = ca.ROOT/'results'/main_label
    main_config = json.loads((main_dir/'config.json').read_text())
    if main_config.get('log_counts', False):
        raise ValueError('These controls require the specified main basis with log_counts=False')
    if main_config.get('shuffle', False):
        raise ValueError('The reference run must use the original unshuffled sequences')
    if not np.array_equal(np.asarray(main_config['nominal_durations']), ca.DURATIONS):
        raise ValueError('Main durations differ from the current feature-analysis code')
    if control not in ('delta01', 'tie2', 'shuffled'):
        raise ValueError(f'Unknown control: {control}')
    folds = tuple(main_config['folds']) if folds is None else tuple(folds)
    if not set(folds).issubset(main_config['folds']):
        raise ValueError('Requested fold has no fitted main model')
    suffix = 'shuffled_fullgrid' if control == 'shuffled' else control
    label = label or main_label.removesuffix('_main')+'_'+suffix
    if label == main_label:
        raise ValueError('A control must not overwrite its reference analysis')
    full_grid = np.asarray(main_config['ridges'], dtype=float) if control == 'shuffled' else None
    if full_grid is not None and (not len(full_grid) or np.any(full_grid <= 0)):
        raise ValueError('Main analysis must supply its positive ridge grid')
    directory = ca.ROOT/'results'/label
    model_dir = ca.ROOT/'models'/label
    checkpoint_dir = directory/'checkpoints'
    if (control == 'shuffled' and (directory/'predictions.csv.gz').exists()
            and not checkpoint_dir.exists()):
        raise ValueError('Old shuffled outputs have no full-grid checkpoint signature; use a new label')
    directory.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    completed_folds = {int(path.name.split('_')[0].removeprefix('fold'))
                       for path in checkpoint_dir.glob('fold*_*.json')}
    if completed_folds-set(folds):
        raise ValueError('Requested fold subset would omit existing checkpoints; resume with all main folds')

    main_predictions = pd.read_csv(main_dir/'predictions.csv.gz')
    source_models = ca.ROOT/'models'/main_label
    main_tie_seed = int(main_config['tie_seed'])
    use_tie_seed = tie_seed if control == 'tie2' else main_tie_seed
    delta = .1 if control == 'delta01' else float(main_config['delta'])
    guard = float(main_config['guard_seconds'])
    cap = int(main_config['cap_per_block_per_duration'])
    record = ca.load_record(ca.ROOT/'raw'/main_config['record'], tie_seed=use_tie_seed)
    windows = ca.construct_windows(record, guard_s=guard, cap=cap, delta=delta)

    # This also verifies that every center used in the control is identical to
    # its reference. The delta control deliberately changes only the side windows.
    for fold in folds:
        center_windows = windows.loc[(windows.block == fold) & (windows.branch == 0)]
        matched_main_rows(main_predictions, center_windows, fold, 'N')
    shuffle = control == 'shuffled'
    tag = f'tie{use_tie_seed}_g{guard:g}_cap{cap}_d{delta:g}_shuffle{int(shuffle)}'
    counts, extra, ordered = ca.build_features(record, windows, ca.ROOT/'cache',
                                               shuffle=shuffle, tag=tag)
    Xn = sparse.hstack((counts, sparse.csr_matrix(extra)), format='csr', dtype=np.float32)
    Xsigma = sparse.hstack((Xn, sparse.csr_matrix(ordered)), format='csr', dtype=np.float32)
    count_names = [f'count_{i//64+1:02d}_{i%64+1:02d}' for i in range(4096)]+ca.COUNT_NAMES
    sigma_names = count_names+ca.ORDER_NAMES
    if Xn.shape[1] != int(main_config['n_count_features']):
        raise ValueError('Control count basis differs in dimension from main basis')
    n_count_features, n_order_features = Xn.shape[1], ordered.shape[1]
    if shuffle:
        # N is reused verbatim, so its large duplicated design and the cache
        # arrays need not coexist with the full Sigma eigendecomposition.
        Xn = None
        del counts, extra, ordered
        gc.collect()
    window_hash = hashlib.sha256(windows[['start_frame', 'end_frame', 'branch']]
                                .to_numpy(dtype='<i8').tobytes()).hexdigest()
    all_predictions, selections, diagnostics, model_sources = [], [], [], []
    center = windows.branch.to_numpy() == 0

    for fold in folds:
        validation_fold = (fold+1) % 5
        train = center & ~windows.block.isin([fold, validation_fold]).to_numpy()
        validation = center & (windows.block.to_numpy() == validation_fold)
        test = windows.block.to_numpy() == fold
        test_windows = windows.loc[test].copy()
        for model, X, names in (('N', Xn, count_names), ('Sigma', Xsigma, sigma_names)):
            source_path = source_models/f'fold{fold}_{model}.npz'
            main_clock, source_metadata = read_clock(source_path, names)
            main_ridge = float(source_metadata['ridge'])
            reused = model == 'N' or control == 'delta01'
            source_info = {'fold':fold, 'model':model, 'path':str(source_path),
                           'sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),
                           'main_selected_ridge':main_ridge, 'reused_model':reused}
            model_sources.append(source_info)
            signature_payload = {'version':2, 'control':control, 'reference_run':main_label,
                'fold':fold, 'model':model, 'source_sha256':source_info['sha256'],
                'window_hash':window_hash, 'tie_seed':use_tie_seed, 'shuffle':shuffle,
                'feature_names_hash':hashlib.sha256(json.dumps(names).encode()).hexdigest(),
                'candidate_grid':full_grid.tolist() if shuffle else [main_ridge],
                'shuffled_dense_limit':6000 if shuffle else None}
            signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
            checkpoint_path = checkpoint_dir/f'fold{fold}_{model}.json'
            checkpoint_predictions = checkpoint_dir/f'fold{fold}_{model}.csv.gz'
            saved_model = model_dir/f'fold{fold}_{model}.npz'
            if checkpoint_path.exists():
                state = json.loads(checkpoint_path.read_text())
                if state.get('signature') != signature:
                    raise ValueError(f'Stale checkpoint policy/model/windows: {checkpoint_path}; use a new label')
                if not checkpoint_predictions.exists() or not saved_model.exists():
                    raise ValueError(f'Incomplete checkpoint: {checkpoint_path}')
                if hashlib.sha256(saved_model.read_bytes()).hexdigest() != state['saved_model_sha256']:
                    raise ValueError(f'Checkpoint model hash differs: {saved_model}')
                pm = matched_main_rows(pd.read_csv(checkpoint_predictions), test_windows, fold, model)
                all_predictions.append(pm)
                selections.extend(state['selections'])
                diagnostics.append(state['diagnostics'])
                print(f'CONTROL_RESUME {label} fold={fold} {model}', flush=True)
                continue
            selection_start = len(selections)
            if reused:
                clock = main_clock
                selected_ridge = main_ridge
                selected_risk = None
                if control != 'delta01':
                    aligned = matched_main_rows(main_predictions, test_windows, fold, model)
                    predictions = aligned.prediction.to_numpy()
                else:
                    predictions = clock.predict(X[test])
                    test_center = test_windows.branch.to_numpy() == 0
                    aligned = matched_main_rows(main_predictions, test_windows.loc[test_center], fold, model)
                    if not np.allclose(predictions[test_center], aligned.prediction.to_numpy(),
                                       rtol=1e-10, atol=1e-8):
                        raise ValueError('Same-clock delta control changed center predictions')
                shutil.copy2(source_path, model_dir/source_path.name)
                selections.append({'record':record.name, 'label':label, 'fold':fold,
                                   'model':model, 'ridge':main_ridge, 'validation_mse':None,
                                   'fit_seconds':0., 'selection_rule':'reuse identical main fitted model'})
                clock_diagnostics = source_metadata.copy()
            else:
                candidates = np.array([main_ridge]) if control == 'tie2' else full_grid
                Xt, Xv = X[train].tocsr(), X[validation].tocsr()
                group = windows.loc[train, 'duration_index'].to_numpy()
                taus = windows.loc[train, 'tau'].to_numpy()
                validation_meta = windows.loc[validation].reset_index(drop=True)
                prepared = None
                if shuffle:
                    print(f'CONTROL_PREPARE {label} fold={fold} Sigma dense_limit=6000', flush=True)
                    prepared = PreparedClockProblem(Xt, group, taus, dense_limit=6000)
                    del Xt
                    print(f'CONTROL_PREPARED {label} fold={fold} active={len(prepared.active)} '
                          f'seconds={prepared.prepare_seconds:.1f}', flush=True)
                best = None
                for ridge in candidates:
                    fit_start = time.monotonic()
                    if prepared is None:
                        candidate = ca.CalibratedClock(ridge).fit(Xt, group, taus)
                    else:
                        candidate = ca.CalibratedClock(ridge)
                        candidate.coef, candidate.intercept, candidate.diagnostics = prepared.solve(ridge)
                    vm = ca.risk_metrics(candidate.predict(Xv), validation_meta)
                    risk = float(np.mean([row['mse'] for row in vm]))
                    selection_rule = ('fixed main selected ridge; not retuned' if control == 'tie2'
                                      else 'minimum validation equal-duration-weight absolute MSE')
                    selections.append({'record':record.name, 'label':label, 'fold':fold,
                                       'model':model, 'ridge':float(ridge), 'validation_mse':risk,
                                       'validation_metrics':vm, 'fit_seconds':time.monotonic()-fit_start,
                                       'selection_rule':selection_rule})
                    if best is None or risk < best[0]:
                        best = (risk, candidate, float(ridge))
                    print(f'CONTROL_FIT {label} fold={fold} Sigma ridge={ridge:g} '
                          f'valMSE={risk:.7g} {time.monotonic()-fit_start:.1f}s', flush=True)
                selected_risk, clock, selected_ridge = best
                if prepared is not None:
                    del prepared
                    gc.collect()
                else:
                    del Xt
                del Xv
                predictions = clock.predict(X[test])
                clock_diagnostics = clock.diagnostics.copy()
                clock.save(model_dir/f'fold{fold}_{model}.npz', names,
                           {'record':record.name, 'fold':fold, 'validation_fold':validation_fold,
                            'tie_seed':use_tie_seed, 'shuffle':shuffle, 'guard_seconds':guard,
                            'nominal_durations':ca.DURATIONS.tolist(), 'log_counts':False,
                            'features_version':1, 'control':control, 'reference_run':main_label,
                            'main_selected_ridge':main_ridge,
                            'penalty_retuned':control == 'shuffled',
                            'candidate_penalties':candidates.tolist(),
                            'control_version':2})

            pm = test_windows.copy()
            pm['prediction'] = predictions
            pm['model'], pm['fold'] = model, fold
            pm['selected_ridge'], pm['record'], pm['run'] = selected_ridge, record.name, label
            all_predictions.append(pm)
            diagnostic_row = clock_diagnostics | {'record':record.name, 'fold':fold,
                             'model':model, 'control':control, 'reused_main_model':reused,
                             'selected_validation_mse':selected_risk}
            diagnostics.append(diagnostic_row)
            # The JSON completion marker is written last, after model and
            # prediction files, so an interrupted model is never reused.
            atomic_predictions(checkpoint_predictions, pm)
            atomic_json(checkpoint_path, {'signature':signature, 'policy':signature_payload,
                        'saved_model_sha256':hashlib.sha256(saved_model.read_bytes()).hexdigest(),
                        'selections':selections[selection_start:], 'diagnostics':diagnostic_row})
            atomic_predictions(directory/'predictions.csv.gz', pd.concat(all_predictions, ignore_index=True))
            atomic_json(directory/'selection.json', selections)
            atomic_json(directory/'solver_diagnostics.json', diagnostics)
        print(f'CONTROL_DONE_FOLD {label} {fold} elapsed={time.monotonic()-began:.1f}s', flush=True)

    configuration = {
        'record':record.name, 'label':label, 'control':control, 'reference_run':main_label,
        'folds':list(folds), 'tie_seed':use_tie_seed, 'shuffle':shuffle,
        'guard_seconds':guard, 'cap_per_block_per_duration':cap, 'delta':delta,
        'nominal_durations':ca.DURATIONS.tolist(), 'log_counts':False,
        'nwindows_total':len(windows), 'n_count_features':n_count_features,
        'n_additional_order_features':n_order_features, 'elapsed_seconds':time.monotonic()-began,
        'center_windows_identical_to_main':True, 'N_model_refitted':False,
        'Sigma_model_refitted':control != 'delta01',
        'Sigma_penalty_retuned':control == 'shuffled',
        'Sigma_candidate_penalties':(full_grid.tolist() if shuffle else 'fixed main selected ridge'),
        'Sigma_penalty_policy':('same full main ridge grid' if shuffle else 'unchanged main ridge'),
        'prepared_dense_limit':6000 if shuffle else None,
        'training_and_validation_use_center_windows_only':True,
        'bootstrap_interpretation':'paired temporal blocks within heldout folds; fitted models held fixed',
        'model_sources':model_sources, 'control_version':2,
        'resume_policy':'atomic per-fold/model checkpoints with policy, source-model, feature and window signatures',
    }
    (directory/'control_config.json').write_text(json.dumps(configuration, indent=2))
    (directory/'config.json').write_text(json.dumps(configuration, indent=2))
    predictions = pd.concat(all_predictions, ignore_index=True)
    atomic_predictions(directory/'predictions.csv.gz', predictions)
    atomic_json(directory/'selection.json', selections)
    atomic_json(directory/'solver_diagnostics.json', diagnostics)
    metrics, comparison = ca.summarize_predictions(predictions, directory, bootstrap=bootstrap,
                                                  seed=bootstrap_seed)
    print(comparison.to_string(index=False), flush=True)
    return predictions, metrics, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-label', required=True)
    parser.add_argument('--control', choices=('delta01', 'tie2', 'shuffled', 'all'), required=True)
    parser.add_argument('--label', help='Output label; defaults to <main prefix>_<control>')
    parser.add_argument('--folds', help='Comma-separated main folds; defaults to every reference fold')
    parser.add_argument('--tie-seed', type=int, default=20261127)
    parser.add_argument('--bootstrap', type=int, default=1500)
    parser.add_argument('--bootstrap-seed', type=int, default=932)
    args = parser.parse_args()
    if args.control == 'all' and args.label is not None:
        parser.error('--label cannot be used with --control all')
    folds = None if args.folds is None else tuple(map(int, args.folds.split(',')))
    controls = ('delta01', 'tie2', 'shuffled') if args.control == 'all' else (args.control,)
    with threadpool_limits(limits=2):
        for control in controls:
            run_control(args.main_label, control, label=args.label, folds=folds,
                        tie_seed=args.tie_seed, bootstrap=args.bootstrap,
                        bootstrap_seed=args.bootstrap_seed)


if __name__ == '__main__':
    main()
