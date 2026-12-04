#!/usr/bin/env python3
"""Aggregate every Stafford recording without selecting by clock performance.

Each recording has equal weight in descriptive cohort summaries. Quantiles are
between-recording quartiles, not confidence intervals. Supplied confidence
intervals retain the original within-recording, fixed-fit bootstrap meaning.

The script deliberately avoids (gain_model-1)/(gain_full-1): this quantity is
unstable when the full model barely improves, and reverses meaning below one.
Instead it reports J_model/J_full and a paired variance-reduction difference
using a common original-count denominator. T/I gains themselves use the matched
augmented-count reference, as required by their additional permutation means.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAUS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
PRIMARY_VARIANTS = (
    'full', 'rec11', 'rec_short', 'R1', 'rec_long',
    'without_recurrence', 'augmented_count', 'T', 'I', 'T_I',
    'R2', 'R4', 'R8', 'rec_16to128', 'rec_256to1024',
    'run_packets_seed20261204', 'within16_seed20261204', 'shuffle',
)
VARIANT_ALIASES = {
    'main': 'full', 'full': 'full', 'shuffle': 'shuffle',
    'only_recurrence': 'rec11',
    'only_recurrence_lags1to8': 'rec_short',
    'only_recurrence_lag1': 'R1',
    'only_recurrence_lag2': 'R2',
    'only_recurrence_lag4': 'R4',
    'only_recurrence_lag8': 'R8',
    'only_recurrence_lags16to1024': 'rec_long',
    'only_recurrence_lags16to128': 'rec_16to128',
    'only_recurrence_lags256to1024': 'rec_256to1024',
    'without_recurrence': 'without_recurrence',
    'count': 'augmented_count', 'count_augmented': 'augmented_count',
    'only_homogeneous_runs': 'T',
    'only_interleaved_returns': 'I',
    'combine_homogeneous_runs+interleaved_returns': 'T_I',
}
REFERENCE = {'T': 'augmented_count', 'I': 'augmented_count', 'T_I': 'augmented_count'}
SUMMARY_METRICS = (
    'gain', 'variance_reduction', 'J_Sigma', 'J_N',
    'precision_relative_full', 'gain_vs_original_count',
    'variance_reduction_vs_original_count',
    'variance_reduction_difference_pp',
    'Sigma_slope', 'N_slope', 'Sigma_bias', 'N_bias',
)


def canonical_variant(name: str) -> str:
    if name in VARIANT_ALIASES:
        return VARIANT_ALIASES[name]
    # Keep separate seeds separate; do not silently average surrogate repeats.
    return re.sub(r'^only_(run_packets|within16)', r'\1', name)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _numbers(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors='coerce')


def _bool(values: pd.Series) -> pd.Series:
    return values.astype('string').fillna('false').str.lower().isin(('true', '1', '1.0'))


def _divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    n, d = _numbers(numerator), _numbers(denominator)
    return (n / d).where(np.isfinite(n) & np.isfinite(d) & (d > 0))


def discover_results(root: Path, result_roots: list[Path] | None = None) -> list[Path]:
    """Prefer the new results tree over identical recovered baseline copies."""
    if result_roots is None:
        files = sorted((root / 'results').glob('*/*/comparison.csv'))
        for variant in ('main', 'shuffle'):
            files.extend(sorted((root / 'pipeline' / 'results' / variant).glob('*/comparison.csv')))
        return files
    folders = result_roots
    files = []
    for folder in folders:
        if not folder.is_absolute():
            folder = root / folder
        files.extend(sorted(folder.glob('*/*/comparison.csv')))
    return files


def read_result(path: Path, root: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    raw_variant = path.parent.parent.name
    variant = canonical_variant(raw_variant)
    data['raw_variant'] = raw_variant
    data['variant'] = variant
    data['comparison_reference'] = REFERENCE.get(variant, 'original_count')
    data['source_comparison'] = _relative(path, root)
    data['available'] = True
    if not data.record_id.eq(path.parent.name).all():
        raise ValueError(f'Record name differs between file and directory: {path}')
    if data.duplicated(['record_id', 'tau']).any():
        raise ValueError(f'Duplicate duration in {path}')
    metrics_path = path.with_name('metrics.csv')
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        fields = [name for name in (
            'variance', 'mean_prediction', 'n_test', 'n_folds',
            'negative_fraction', 'response_identified',
            'calibration_within_10percent', 'J_lo', 'J_hi',
            'response_slope_lo', 'response_slope_hi',
        ) if name in metrics]
        for model in ('N', 'Sigma'):
            sub = metrics.loc[metrics.model.eq(model), ['record_id', 'tau', *fields]]
            sub = sub.rename(columns={field: f'{model}_{field}' for field in fields})
            data = data.merge(sub, on=['record_id', 'tau'], how='left', validate='one_to_one')
    return data


def read_rho_candidates(path: Path, root: Path) -> list[dict]:
    """Flatten all candidates and their per-duration validation errors."""
    source = path.with_name('selection.json')
    if not source.exists() and canonical_variant(path.parent.parent.name) == 'full':
        source = root / 'pipeline' / 'results' / 'main' / path.parent.name / 'selection.json'
    if not source.exists():
        return []
    trials = json.loads(source.read_text())
    if isinstance(trials, dict):
        trials = trials.get('selection', trials.get('trials', []))
    chosen = {}
    # The actual selected coefficient file metadata is authoritative.
    for fit in source.parent.glob('fold*_fit.json'):
        match = re.fullmatch(r'fold(\d+)(?:_(N|Sigma))?_fit.json', fit.name)
        if not match:
            continue
        diagnostic = json.loads(fit.read_text()).get('diagnostics', {})
        model = match.group(2) or diagnostic.get('model', 'Sigma')
        if 'ridge' in diagnostic:
            chosen[(int(match.group(1)), model)] = float(diagnostic['ridge'])
    # New compact runners may save only selection.json. Minimum validation MSE
    # is then the documented rule; ties retain their first grid occurrence.
    for trial in trials:
        key = (int(trial['fold']), trial.get('model', 'Sigma'))
        if key in chosen:
            continue
        group = [t for t in trials if (int(t['fold']), t.get('model', 'Sigma')) == key]
        best = min(group, key=lambda t: float(t['validation_mse']))
        chosen[key] = float(best['ridge'])
    rows = []
    for trial in trials:
        model = trial.get('model', 'Sigma')
        base = {
            'record_id': path.parent.name,
            'variant': canonical_variant(path.parent.parent.name),
            'raw_variant': path.parent.parent.name,
            'model': model, 'fold': int(trial['fold']),
            'rho': float(trial['ridge']),
            'validation_mse_all_durations': float(trial['validation_mse']),
            'selected': float(trial['ridge']) == chosen[(int(trial['fold']), model)],
            'source_selection': _relative(source, root),
        }
        details = trial.get('validation_metrics', [])
        for detail in details or [{}]:
            row = dict(base)
            row.update({f'validation_{key}': value for key, value in detail.items()})
            rows.append(row)
    return rows


def _deduplicate_sources(tables: list[pd.DataFrame], paths: list[Path]) -> tuple[pd.DataFrame, list[Path]]:
    """A saved baseline may exist in both results/full and pipeline/results/main."""
    accepted, accepted_paths, seen = [], [], {}
    for table, path in zip(tables, paths):
        key = (str(table.record_id.iloc[0]), str(table.variant.iloc[0]))
        if key in seen:
            first = seen[key].sort_values('tau')
            other = table.sort_values('tau')
            columns = [c for c in ('tau', 'J_N', 'J_Sigma', 'J_ratio', 'variance_reduction')
                       if c in first and c in other]
            if len(first) != len(other) or not np.allclose(
                    first[columns].to_numpy(float), other[columns].to_numpy(float),
                    rtol=1e-7, atol=1e-9, equal_nan=True):
                raise ValueError(f'Conflicting copies of {key}: {first.source_comparison.iloc[0]} and {path}')
            continue
        seen[key] = table
        accepted.append(table)
        accepted_paths.append(path)
    return pd.concat(accepted, ignore_index=True), accepted_paths


def add_comparisons(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data['gain'] = _numbers(data.J_ratio)
    for name in ('N_variance', 'Sigma_variance'):
        if name not in data:
            data[name] = np.nan
    data['variance_reduction'] = _numbers(data.variance_reduction)
    measured_reduction = 1 - _divide(data.Sigma_variance, data.N_variance)
    both = measured_reduction.notna() & data.variance_reduction.notna()
    if not np.allclose(measured_reduction[both], data.loc[both, 'variance_reduction'],
                       rtol=1e-7, atol=1e-8):
        raise ValueError('Stored variance_reduction does not equal 1 - V_model/V_reference')
    data.loc[measured_reduction.notna(), 'variance_reduction'] = measured_reduction.dropna()
    base_columns = {
        'J_N': 'original_count_J', 'J_Sigma': 'full_J',
        'N_variance': 'original_count_variance', 'Sigma_variance': 'full_variance',
        'gain': 'full_gain', 'variance_reduction': 'full_variance_reduction',
    }
    base = data.loc[data.variant.eq('full'), ['record_id', 'tau', *base_columns]].rename(columns=base_columns)
    data = data.merge(base, on=['record_id', 'tau'], how='left', validate='many_to_one')
    augmented = data.loc[data.variant.eq('augmented_count'), ['record_id', 'tau', 'J_Sigma', 'Sigma_variance']]
    augmented = augmented.rename(columns={'J_Sigma': 'augmented_count_J', 'Sigma_variance': 'augmented_count_variance'})
    data = data.merge(augmented, on=['record_id', 'tau'], how='left', validate='many_to_one')
    expected_reference = data.original_count_J.where(
        ~data.comparison_reference.eq('augmented_count'), data.augmented_count_J)
    check = data.J_N.notna() & expected_reference.notna()
    if not np.allclose(data.loc[check, 'J_N'], expected_reference[check], rtol=2e-7, atol=1e-9):
        bad = data.loc[check & ~np.isclose(data.J_N, expected_reference, rtol=2e-7, atol=1e-9),
                       ['record_id', 'tau', 'variant', 'comparison_reference', 'J_N']]
        raise ValueError(f'Count reference does not match the intended baseline:\n{bad}')
    data['precision_relative_full'] = _divide(data.J_Sigma, data.full_J)
    data['gain_vs_original_count'] = _divide(data.J_Sigma, data.original_count_J)
    data['variance_reduction_vs_original_count'] = 1 - _divide(data.Sigma_variance, data.original_count_variance)
    data['variance_reduction_difference_pp'] = 100 * (
        data.variance_reduction_vs_original_count - data.full_variance_reduction)
    data['gain_above_one'] = data.gain.gt(1)
    data['gain_interval_above_one'] = _numbers(data.J_ratio_lo).gt(1)
    data['precision_at_least_90pct_full'] = data.precision_relative_full.ge(0.9)
    data['improves_and_at_least_90pct_full'] = data.gain_above_one & data.precision_at_least_90pct_full
    return data


def cohort_summary(data: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cohorts = [('All', manifest.record_id.tolist())]
    cohorts.extend((genotype, manifest.loc[manifest.genotype.eq(genotype), 'record_id'].tolist())
                   for genotype in ('WT', 'Beta2KO'))
    for cohort, record_ids in cohorts:
        subset = data.loc[data.record_id.isin(record_ids)]
        for (variant, tau), group in subset.groupby(['variant', 'tau'], sort=False):
            available = group.loc[_bool(group.available)]
            row = {'cohort': cohort, 'variant': variant, 'tau': tau,
                   'n_expected_records': len(record_ids), 'n_available_records': len(available),
                   'complete': len(available) == len(record_ids),
                   'comparison_reference': REFERENCE.get(variant, 'original_count')}
            for metric in SUMMARY_METRICS:
                values = _numbers(available[metric]).replace([np.inf, -np.inf], np.nan).dropna()
                row[f'{metric}_n'] = len(values)
                for suffix, quantile in (('median', .5), ('q25', .25), ('q75', .75)):
                    row[f'{metric}_{suffix}'] = values.quantile(quantile) if len(values) else np.nan
                row[f'{metric}_min'] = values.min() if len(values) else np.nan
                row[f'{metric}_max'] = values.max() if len(values) else np.nan
            for flag in ('gain_above_one', 'gain_interval_above_one',
                         'precision_at_least_90pct_full', 'improves_and_at_least_90pct_full',
                         'bootstrap_reliable', 'both_responses_identified', 'both_calibrated_10percent'):
                row[f'n_{flag}'] = int(_bool(available[flag]).sum()) if flag in available else 0
            for model in ('N', 'Sigma'):
                row[f'n_{model}_bias_gt10percent'] = int(_numbers(available[f'{model}_bias']).abs().gt(.1).sum())
                row[f'n_{model}_slope_nonpositive'] = int(_numbers(available[f'{model}_slope']).le(0).sum())
                flag = f'{model}_response_identified'
                row[f'n_{model}_response_unidentified'] = int((~_bool(available[flag]) & available[flag].notna()).sum()) if flag in available else 0
            row['n_either_bias_gt10percent'] = int((
                _numbers(available.N_bias).abs().gt(.1) | _numbers(available.Sigma_bias).abs().gt(.1)).sum())
            row['n_either_response_unidentified'] = int((
                ~_bool(available.both_responses_identified) & available.both_responses_identified.notna()).sum()) if 'both_responses_identified' in available else 0
            row['n_bootstrap_unreliable'] = int((
                ~_bool(available.bootstrap_reliable) & available.bootstrap_reliable.notna()).sum()) if 'bootstrap_reliable' in available else 0
            rows.append(row)
    return pd.DataFrame(rows)


def control_diagnostics(root: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    """Describe the realized packet-chain mixing without claiming uniformity."""
    rows = []
    for path in sorted((root / 'controls_features').glob('*/*/transform_diagnostics.csv')):
        config_path = path.with_name('transformation.json')
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text())
        diagnostics = pd.read_csv(path)
        for tau, group in diagnostics.groupby('tau', sort=True):
            proposals = group.proposed_swaps.sum()
            packets = group.run_packets.sum()
            events = group.n_events.sum()
            row = {
                'record_id': config['record_id'], 'transform': config['transform'],
                'seed': config['seed'], 'tau': tau, 'n_windows': len(group),
                'n_nonempty_windows': int(group.n_events.gt(0).sum()),
                'accepted_swap_fraction': group.accepted_swaps.sum() / proposals if proposals else np.nan,
                'moved_packet_position_fraction': group.moved_packets.sum() / packets if packets else np.nan,
                'changed_event_label_fraction': np.dot(group.label_fraction_changed, group.n_events) / events if events else np.nan,
                'n_nonempty_windows_with_unchanged_labels': int((group.n_events.gt(0) & group.label_fraction_changed.eq(0)).sum()),
                'maximum_R1_excess_difference': float((group.R1_excess_surrogate - group.R1_excess_original).abs().max()),
                'counts_preserved_every_window': config['counts_preserved_every_window'],
                'preserves_per_unit_maximal_run_length_multiset': config['preserves_per_unit_maximal_run_length_multiset'],
                'preserves_R1_exactly': config['preserves_R1_exactly'],
                'sample_mapping_agreement': config['sample_mapping_agreement'],
                'source_diagnostics': _relative(path, root),
            }
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).merge(manifest[['record_id', 'genotype']], on='record_id', validate='many_to_one')


def summarize(root: Path, output: Path | None = None, manifest_path: Path | None = None,
              result_roots: list[Path] | None = None, required_variants=PRIMARY_VARIANTS,
              require_complete=False, expected_records=29, primary_tau=8.0) -> dict:
    root = root.resolve()
    output = output or root / 'summary'
    if manifest_path is None:
        manifest_path = root / 'cohort_manifest.csv'
        if not manifest_path.exists():
            manifest_path = root / 'source_metadata.csv'
    manifest = pd.read_csv(manifest_path)
    if manifest.record_id.duplicated().any():
        raise ValueError('The recording manifest contains duplicate record identifiers')
    if len(manifest) != expected_records:
        raise ValueError(f'Expected {expected_records} recordings, manifest contains {len(manifest)}')
    if expected_records == 29 and manifest.genotype.value_counts().to_dict() != {'WT': 17, 'Beta2KO': 12}:
        raise ValueError('The Stafford cohort must contain all 17 WT and 12 Beta2KO recordings')
    paths = discover_results(root, result_roots)
    if not paths:
        raise FileNotFoundError('No per-record comparison.csv files found')
    data, paths = _deduplicate_sources([read_result(path, root) for path in paths], paths)
    unknown = set(data.record_id) - set(manifest.record_id)
    if unknown:
        raise ValueError(f'Results include records outside the cohort: {sorted(unknown)}')
    unexpected_tau = sorted(set(data.tau) - set(TAUS))
    if unexpected_tau:
        raise ValueError(f'Unexpected observation durations: {unexpected_tau}')
    variants = list(dict.fromkeys([*required_variants, *data.variant.unique().tolist()]))
    grid = pd.MultiIndex.from_product(
        [manifest.record_id.tolist(), variants, TAUS], names=['record_id', 'variant', 'tau']).to_frame(index=False)
    data = grid.merge(data, on=['record_id', 'variant', 'tau'], how='left', validate='one_to_one')
    data['available'] = _bool(data.available)
    data['comparison_reference'] = data.variant.map(lambda name: REFERENCE.get(name, 'original_count'))
    data = add_comparisons(data)
    meta_columns = [name for name in (
        'record_id', 'genotype', 'region', 'date', 'session_on_date',
        'genotype_date_group', 'biological_replication_unit', 'units',
        'total_rate_Hz', 'age_postnatal_days', 'temperature_C',
    ) if name in manifest]
    data = data.drop(columns=[c for c in meta_columns if c != 'record_id' and c in data], errors='ignore')
    data = data.merge(manifest[meta_columns], on='record_id', how='left', validate='many_to_one')
    data = data.sort_values(['genotype', 'record_id', 'variant', 'tau']).reset_index(drop=True)
    summary = cohort_summary(data, manifest)
    required = data.variant.isin(required_variants)
    missing = data.loc[required & ~data.available, ['record_id', 'variant', 'tau']]
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / 'all_record_results.csv', index=False)
    data.loc[np.isclose(data.tau, primary_tau)].to_csv(output / f'all_records_at_{primary_tau:g}s.csv', index=False)
    summary.to_csv(output / 'cohort_summary.csv', index=False)
    rho = [row for path in paths for row in read_rho_candidates(path, root)]
    if rho:
        pd.DataFrame(rho).merge(manifest[['record_id', 'genotype']], on='record_id', validate='many_to_one').to_csv(
            output / 'all_rho_validation.csv', index=False)
    controls = control_diagnostics(root, manifest)
    if len(controls):
        controls.to_csv(output / 'control_mixing_summary.csv', index=False)
    status = {'records': len(manifest), 'required_variants': len(required_variants),
              'available_primary_rows': int((required & data.available).sum()),
              'expected_primary_rows': int(required.sum()), 'missing_primary_rows': len(missing),
              'output': str(output)}
    print(json.dumps(status), flush=True)
    if require_complete and len(missing):
        raise RuntimeError(f'{len(missing)} required record/model/duration results are missing; see available column in all_record_results.csv')
    return {'results': data, 'summary': summary, 'status': status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--result-root', type=Path, action='append', dest='result_roots')
    parser.add_argument('--variants', nargs='+', default=list(PRIMARY_VARIANTS))
    parser.add_argument('--expected-records', type=int, default=29)
    parser.add_argument('--primary-tau', type=float, default=8.0)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    summarize(args.root, args.output, args.manifest, args.result_roots, args.variants,
              args.require_complete, args.expected_records, args.primary_tau)


if __name__ == '__main__':
    main()
