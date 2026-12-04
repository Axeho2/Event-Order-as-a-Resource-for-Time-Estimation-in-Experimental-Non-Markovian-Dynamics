#!/usr/bin/env python3
"""Collect fitted order coefficients; magnitudes are not additive importance."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    rows = []
    for path in sorted((root / 'models').glob('*/*/fold*_Sigma.npz')):
        variant, record = path.parts[-3:-1]
        fold = int(path.stem.split('_')[0][4:])
        with np.load(path, allow_pickle=False) as saved:
            for name, coefficient in zip(saved['feature_names'].astype(str), saved['coef']):
                if name.startswith(('repeat_lag', 'homogeneous_q', 'interleaved_return_lag')) and name.endswith('_excess'):
                    rows.append({'record_id': record,
                                 'genotype': 'WT' if record.startswith('WT_') else 'Beta2KO',
                                 'variant': variant, 'fold': fold, 'statistic': name,
                                 'coefficient_seconds': float(coefficient)})
    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError('No completed recurrence/run models found')
    group = result.groupby(['record_id', 'genotype', 'variant', 'statistic']).coefficient_seconds
    signs = group.agg(['count', 'min', 'median', 'max']).reset_index()
    signs['positive_folds'] = group.apply(lambda x: int((x > 0).sum())).to_numpy()
    signs['negative_folds'] = group.apply(lambda x: int((x < 0).sum())).to_numpy()
    signs['zero_folds'] = group.apply(lambda x: int((x == 0).sum())).to_numpy()
    signs['all_folds_positive'] = signs.positive_folds.eq(5)
    signs['all_folds_negative'] = signs.negative_folds.eq(5)
    cohort = signs.groupby(['genotype', 'variant', 'statistic']).agg(
        n_records=('record_id', 'count'),
        n_records_all_folds_positive=('all_folds_positive', 'sum'),
        n_records_all_folds_negative=('all_folds_negative', 'sum'),
        median_coefficient_seconds=('median', 'median')).reset_index()
    destination = root / 'summary'
    destination.mkdir(exist_ok=True)
    result.to_csv(destination / 'order_coefficients.csv', index=False)
    signs.to_csv(destination / 'order_coefficient_signs_by_record.csv', index=False)
    cohort.to_csv(destination / 'order_coefficient_signs_by_genotype.csv', index=False)
    print(f'Saved {len(result)} order coefficients across {result.record_id.nunique()} records.')


if __name__ == '__main__':
    main()
