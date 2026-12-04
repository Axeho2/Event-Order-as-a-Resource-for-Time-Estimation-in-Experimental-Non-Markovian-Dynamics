#!/usr/bin/env python3
"""Post hoc physical descriptions; these timestamps are never clock inputs."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pipeline' / 'src'))
import clock_analysis as ca


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', nargs='+')
    args = parser.parse_args()
    manifest = pd.read_csv(ROOT / 'cohort_manifest.csv')
    records = args.records or manifest.record_id.tolist()
    rates, recurrences, runs = [], [], []
    for record_id in records:
        record = ca.read_record(record_id)
        labels, frames = record['labels'], record['frame']
        n, m = len(labels), len(record['unit_names'])
        duration = record['stop'] / record['fs']
        counts = np.bincount(labels, minlength=m)
        frequencies = counts / duration
        genotype = 'WT' if record_id.startswith('WT_') else 'Beta2KO'
        rates.append(dict(record_id=record_id, genotype=genotype,
                          duration_seconds=duration, n_units=m, n_events=n,
                          mean_unit_frequency_Hz=float(np.mean(frequencies)),
                          median_unit_frequency_Hz=float(np.median(frequencies)),
                          maximum_unit_frequency_Hz=float(np.max(frequencies)),
                          n_units_above_15Hz=int(np.sum(frequencies > 15)),
                          fraction_events_above_15Hz=float(np.sum(counts[frequencies > 15]) / n)))
        starts = np.r_[0, 1 + np.flatnonzero(labels[1:] != labels[:-1])]
        ends = np.r_[starts[1:], n]
        lengths = ends - starts
        spans = (frames[ends - 1] - frames[starts]) / record['fs']
        run_id = np.repeat(np.arange(len(starts)), lengths)
        for threshold in (1, 2, 3, 5, 9):
            selected = lengths >= threshold
            q = np.quantile(spans[selected], [.25, .5, .75]) if selected.any() else [np.nan]*3
            runs.append(dict(record_id=record_id, genotype=genotype,
                             minimum_run_length=threshold, n_runs=int(selected.sum()),
                             fraction_events=float(lengths[selected].sum() / n),
                             physical_span_q25_seconds=q[0],
                             physical_span_median_seconds=q[1], physical_span_q75_seconds=q[2]))
        repeat_probability = np.sum(counts.astype(float) * (counts - 1)) / (n * (n - 1)) if n >= 2 else 0.
        for lag in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
            if n <= lag:
                continue
            same = labels[:-lag] == labels[lag:]
            contiguous = run_id[:-lag] == run_id[lag:]
            for kind, mask in [('all_recurrence', same), ('within_same_run', contiguous),
                               ('interleaved_return', same & ~contiguous)]:
                intervals = (frames[lag:][mask] - frames[:-lag][mask]) / record['fs']
                q = np.quantile(intervals, [.25, .5, .75]) if len(intervals) else [np.nan]*3
                recurrences.append(dict(record_id=record_id, genotype=genotype,
                                        event_lag=lag, pattern=kind,
                                        n_pairs=int(mask.sum()), fraction_all_pairs=float(mask.mean()),
                                        whole_record_permutation_expected_R=(n-lag)*repeat_probability,
                                        physical_interval_q25_seconds=q[0],
                                        physical_interval_median_seconds=q[1],
                                        physical_interval_q75_seconds=q[2],
                                        fraction_interval_zero=float(np.mean(intervals == 0)) if len(intervals) else np.nan,
                                        fraction_interval_below_2ms=float(np.mean(intervals < .002)) if len(intervals) else np.nan,
                                        fraction_interval_below_100ms=float(np.mean(intervals < .1)) if len(intervals) else np.nan,
                                        scope='whole-record descriptive statistics; not clock inputs'))
        print(record_id, f'{m} units; max mean frequency {frequencies.max():.3f} Hz', flush=True)
    dest = ROOT / 'summary'
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rates).to_csv(dest / 'record_frequencies.csv', index=False)
    pd.DataFrame(recurrences).to_csv(dest / 'recurrence_physical_intervals.csv', index=False)
    pd.DataFrame(runs).to_csv(dest / 'same_label_run_description.csv', index=False)


if __name__ == '__main__':
    main()
