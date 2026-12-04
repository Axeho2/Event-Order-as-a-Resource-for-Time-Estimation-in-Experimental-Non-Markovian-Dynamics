#!/usr/bin/env python3
"""Export the measured Stafford recurrence results for Fig. 3.

Usage: python export_recurrence_plot_data.py [all_record_results.csv]
The CSV is the unchanged summary of the complete 29-record analysis.
"""
from pathlib import Path
import argparse
import pandas as pd

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results', nargs='?', type=Path, default=root.parent / 'summary/all_record_results.csv')
a = parser.parse_args()
d = pd.read_csv(a.results)
assert d.record_id.nunique() == 29
assert not d.duplicated(['record_id', 'variant', 'tau']).any()
assert set(d.tau.unique()) == {0.5, 1, 2, 4, 8, 16}

def summarize(v):
    lo, mid, hi = v.quantile([0.25, 0.5, 0.75])
    return mid, mid - lo, hi - mid

def save(rows, name, columns):
    pd.DataFrame(rows, columns=columns).to_csv(root / 'data' / name, sep='\t', index=False, float_format='%.10g')

for g, filename, n in [('WT', 'wt', 17), ('Beta2KO', 'ko', 12)]:
    rows = []
    for tau in sorted(d.tau.unique()):
        vals = [d.loc[(d.genotype == g) & (d.tau == tau) & (d.variant == k), 'gain'] for k in ['full', 'rec_short']]
        assert all(len(v) == n for v in vals)
        rows.append([tau, *summarize(vals[0]), *summarize(vals[1])])
    save(rows, f'recurrence_{filename}_tau.dat', ['tau', 'full', 'full_minus', 'full_plus', 'short', 'short_minus', 'short_plus'])
    scatter = d[(d.genotype == g) & (d.tau == 8) & (d.variant == 'rec_short')].sort_values('record_id')
    assert len(scatter) == n
    scatter[['full_J', 'J_Sigma']].rename(columns={'full_J':'J_full','J_Sigma':'J_short'}).to_csv(root/'data'/f'recurrence_{filename}_scatter.dat',sep='\t',index=False,float_format='%.10g')

for name, variants in [('lags', ['rec_short', 'rec_16to128', 'rec_256to1024']),
                       ('patterns', ['T','I','T_I']),
                       ('controls', ['full','run_packets_seed20261204','within16_seed20261204','shuffle'])]:
    rows=[]
    for i,k in enumerate(variants,1):
        vals=[d.loc[(d.genotype==g)&(d.tau==8)&(d.variant==k),'gain'] for g in ['WT','Beta2KO']]
        assert [len(v) for v in vals]==[17,12]
        rows.append([i,*summarize(vals[0]),*summarize(vals[1])])
    save(rows,f'recurrence_{name}.dat',['group','WT','WT_minus','WT_plus','KO','KO_minus','KO_plus'])
