#!/usr/bin/env python3
"""Aggregate and plot the original-record survey and primary-clock controls.

Only completed analyses are aggregated. The heatmap displays every eligible
record from the raw-data audit; unfinished analyses remain explicitly missing.
No fitted models or numerical result files are changed by this script.

Outputs:
  results/all_record_metrics.csv
  results/all_record_comparison.csv
  results/survey_summary.csv           (0.8 s and 1.6 s, including pending rows)
  results/control_comparison.csv
  figures/all_record_clock_survey.{pdf,svg,png}
  figures/d2_clock_controls.{pdf,svg,png}
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAUS = np.array([.05, .1, .2, .4, .8, 1.6])
CALIBRATION_BIAS_THRESHOLD = .10
PRIMARY = {'BIC_recordings/d2_basal.mat': 'd2_basal_main',
           'BIC_recordings/d2_BIC.mat': 'd2_BIC_main'}
EXCLUDED = {'BIC_recordings/d1_basal.mat', 'BIC_recordings/d1_BIC.mat',
            'SPONT_recordings/d12_spont.mat', 'SPONT_recordings/d13_spont.mat',
            'SPONT_recordings/d14_spont.mat'}
CONTROL_CONFIG = [
    ('delta01', 'Finite-difference step', r'$\delta=0.10$', '#24718A', '--', 's'),
    ('tie2', 'Unresolved same-frame order', 'Second tie seed', '#AA7D19', '--', '^'),
    # The earlier three-candidate shuffle was superseded by this fair control,
    # which uses exactly the same full seven-penalty grid as the main analysis.
    # Do not silently fall back to the superseded run when this one is pending.
    ('shuffled_fullgrid', 'Conditional order shuffle', 'Shuffle; full-grid refit', '#2E8A61', '--', 'D'),
]


def configure():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.labelsize': 10, 'axes.titlesize': 11,
        'axes.linewidth': .8, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'legend.frameon': False,
        'lines.linewidth': 1.7, 'lines.markersize': 4.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 200, 'figure.facecolor': 'white',
        'axes.spines.top': False, 'axes.spines.right': False,
    })


def save_figure(fig, output, stem):
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(output/f'{stem}.{ext}', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def record_label(record):
    category, filename = record.split('/')
    category = category.removesuffix('_recordings')
    stem = filename.removesuffix('.mat')
    return f'{category} / {stem.replace("_", " ")}'


def sort_key(record):
    if record in PRIMARY:
        return (0, 0 if 'basal' in record else 1, '')
    category, filename = record.split('/')
    rank = {'BIC_recordings': 1, 'APV_recordings': 2, 'SPONT_recordings': 3}[category]
    number = int(re.match(r'd(\d+)', filename).group(1))
    # Keep basal before each pharmacological counterpart.
    condition = '0' if 'basal' in filename else '1'+filename
    return (rank, number, condition)


def eligible_audit():
    audit = json.loads((ROOT/'audit'/'raw_audit.json').read_text())
    rows = [row for row in audit['records']
            if row['physical_seconds_metadata_available'] and row['record'] not in EXCLUDED]
    return sorted(rows, key=lambda row: sort_key(row['record']))


def read_complete(directory):
    required = [directory/f for f in ('metrics.csv', 'comparison.csv', 'fold_metrics.csv', 'config.json')]
    if not all(p.exists() for p in required):
        return None
    metrics, comparison, folds = (pd.read_csv(p) for p in required[:3])
    config = json.loads(required[3].read_text())
    if len(metrics) != 12 or len(comparison) != 6:
        return None
    if set(metrics.model) != {'N', 'Sigma'}:
        return None
    expected_folds = len(config.get('folds', []))
    if expected_folds and (metrics.n_folds != expected_folds).any():
        return None
    if metrics.record.nunique() != 1 or comparison.record.nunique() != 1:
        raise ValueError(f'Unexpected multiple recordings: {directory}')
    if not np.array_equal(np.sort(metrics.duration_index.unique()), np.arange(6)):
        return None
    return metrics, comparison, folds, config


def aggregate(audit_rows):
    completed = {}
    candidates = [ROOT/'results'/run for run in PRIMARY.values()]
    candidates += sorted((ROOT/'results').glob('screen_*'))
    eligible = {row['record']: row for row in audit_rows}
    metric_frames, comparison_frames = [], []
    for directory in candidates:
        loaded = read_complete(directory)
        if loaded is None:
            continue
        metrics, comparison, folds, config = loaded
        record = str(metrics.record.iloc[0])
        if record not in eligible:
            continue
        if record in completed:
            raise ValueError(f'Multiple survey runs for the same record: {record}')
        metadata = eligible[record]
        completed[record] = loaded
        role = 'primary' if record in PRIMARY else 'survey'
        max_bias = metrics.groupby('duration_index')['relative_bias'].apply(lambda x: x.abs().max())
        for frame in (metrics, comparison):
            frame['analysis_role'] = role
            frame['record_label'] = record_label(record)
            frame['recording_duration_seconds'] = metadata['duration_seconds']
            frame['sampling_frequency_hz'] = metadata['sampling_frequency_hz']
            frame['active_electrodes'] = metadata['active_channels']
            frame['recording_spike_count'] = metadata['nonzero_spike_events']
            frame['adjacent_same_frame_fraction'] = metadata['adjacent_tied_event_fraction']
            frame['max_abs_relative_bias_either_estimator'] = frame.duration_index.map(max_bias)
            frame['calibration_flag_abs_bias_gt_10pct'] = (
                frame['max_abs_relative_bias_either_estimator'] > CALIBRATION_BIAS_THRESHOLD)
        metric_frames.append(metrics)
        comparison_frames.append(comparison)
    if metric_frames:
        metrics_all = pd.concat(metric_frames, ignore_index=True)
        comparisons_all = pd.concat(comparison_frames, ignore_index=True)
        metrics_all.to_csv(ROOT/'results'/'all_record_metrics.csv', index=False)
        comparisons_all.to_csv(ROOT/'results'/'all_record_comparison.csv', index=False)
    summary = []
    for metadata in audit_rows:
        record = metadata['record']
        for nominal_tau in (.8, 1.6):
            row = {'record': record, 'record_label': record_label(record),
                   'analysis_role': 'primary' if record in PRIMARY else 'survey',
                   'nominal_tau': nominal_tau,
                   'status': 'complete' if record in completed else 'pending',
                   'recording_duration_seconds': metadata['duration_seconds'],
                   'sampling_frequency_hz': metadata['sampling_frequency_hz'],
                   'active_electrodes': metadata['active_channels'],
                   'recording_spike_count': metadata['nonzero_spike_events'],
                   'adjacent_same_frame_fraction': metadata['adjacent_tied_event_fraction'],
                   'calibration_flag_abs_bias_gt_10pct': None,
                   'calibration_flag_criterion': 'either estimator has abs(relative_bias)>0.10 at this duration'}
            if record in completed:
                metrics, comparison, _, config = completed[record]
                pair = comparison.loc[np.isclose(comparison.nominal_tau, nominal_tau)].iloc[0]
                for key in ('tau', 'J_ratio_Sigma_over_N', 'J_ratio_lo', 'J_ratio_hi',
                            'variance_ratio_N_over_Sigma', 'MSE_ratio_N_over_Sigma',
                            'variance_reduction_fraction'):
                    row[key] = pair[key]
                row['run'] = str(pair['run'])
                row['calibration_flag_abs_bias_gt_10pct'] = bool(pair['calibration_flag_abs_bias_gt_10pct'])
                row['max_abs_relative_bias_either_estimator'] = pair['max_abs_relative_bias_either_estimator']
                for model in ('N', 'Sigma'):
                    m = metrics.loc[(metrics.model == model) & np.isclose(metrics.nominal_tau, nominal_tau)].iloc[0]
                    for key in ('n_test', 'n_folds', 'mean_prediction', 'relative_bias',
                                'response_slope', 'variance', 'mse', 'J', 'negative_fraction'):
                        row[f'{key}_{model}'] = m[key]
            summary.append(row)
    pd.DataFrame(summary).to_csv(ROOT/'results'/'survey_summary.csv', index=False)
    return completed


def survey_heatmap(audit_rows, completed, output):
    values = np.full((len(audit_rows), 6), np.nan)
    calibration_flags = np.zeros((len(audit_rows), 6), dtype=bool)
    for row, metadata in enumerate(audit_rows):
        if metadata['record'] not in completed:
            continue
        comparison = completed[metadata['record']][1]
        for _, point in comparison.iterrows():
            values[row, int(point.duration_index)] = point.J_ratio_Sigma_over_N
            calibration_flags[row, int(point.duration_index)] = bool(point.calibration_flag_abs_bias_gt_10pct)
    logvalues = np.log2(values)
    finite = logvalues[np.isfinite(logvalues)]
    limit = max(1., float(np.ceil(np.max(np.abs(finite)) * 2) / 2)) if finite.size else 1.
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#EAECEF')
    fig, ax = plt.subplots(figsize=(10.8, 10.5))
    im = ax.imshow(logvalues, aspect='auto', cmap=cmap,
                   norm=TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit), interpolation='nearest')
    ax.set_xticks(np.arange(6), labels=[f'{t:g}' for t in TAUS])
    labels = [record_label(row['record']) + ('  [primary]' if row['record'] in PRIMARY else '')
              for row in audit_rows]
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_xlabel(r'True observation duration $\tau$ (s)')
    ax.tick_params(axis='both', length=0)
    for r in range(len(audit_rows)):
        for c in range(6):
            if np.isfinite(values[r, c]):
                color = 'white' if abs(logvalues[r, c]) > .64*limit else '#1F252C'
                value = values[r, c]
                annotation = f'{value:.2f}' if value < 100 else f'{value:.0f}'
                if calibration_flags[r, c]:
                    annotation += '†'
                ax.text(c, r, annotation, ha='center', va='center', color=color, fontsize=9)
            else:
                ax.text(c, r, '—', ha='center', va='center', color='#777E87', fontsize=9)
    for edge in (1.5, 5.5, 9.5):
        if edge < len(audit_rows):
            ax.axhline(edge, color='white', linewidth=2.)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=.035, fraction=.045)
    cb.set_label(r'$\log_2(J_\Sigma/J_N)$')
    cb.ax.yaxis.set_major_locator(FixedLocator(np.arange(-int(np.floor(limit)), int(np.floor(limit))+1)))
    n = len(completed)
    qualifier = '' if n == len(audit_rows) else f' ({n}/{len(audit_rows)} completed)'
    fig.suptitle('Ordered-record timing precision across recordings'+qualifier,
                 x=.05, y=.99, ha='left', fontsize=15)
    fig.text(.05,.018,
             r'Cell numbers: $J_\Sigma/J_N$, including the measured response correction. Gray cells: unavailable results.'+'\n'
             '† Either estimator has >10% absolute relative mean bias at this duration; the clock is poorly calibrated.\n'
             'Rows are eligible file versions, not independent biological replicates.\n'
             'Check survey_summary.csv for calibration, uncertainty intervals, and unresolved same-frame event fractions.',
             fontsize=9, color='#454B54', va='bottom')
    fig.subplots_adjust(left=.26, right=.91, bottom=.15, top=.93)
    save_figure(fig, output, 'all_record_clock_survey')


def tau_axis(ax):
    ax.set_xscale('log', base=2)
    ax.xaxis.set_major_locator(FixedLocator(TAUS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax.minorticks_off()
    ax.set_xlabel(r'True duration $\tau$ (s)')
    ax.grid(axis='y', color='#DADDE1', linewidth=.6, alpha=.65)
    ax.set_axisbelow(True)


def plot_ratio(ax, comparison, label, color, linestyle='-', marker='o'):
    g = comparison.sort_values('tau')
    ax.plot(g.tau, g.J_ratio_Sigma_over_N, label=label, color=color, linestyle=linestyle, marker=marker)
    ax.fill_between(g.tau, g.J_ratio_lo, g.J_ratio_hi, color=color, alpha=.11, linewidth=0.)


def control_figure(output):
    fig, axes = plt.subplots(2,3,figsize=(12.8,7.3),squeeze=False)
    available = []
    any_main = False
    for row, base in enumerate(('d2_basal', 'd2_BIC')):
        main = read_complete(ROOT/'results'/f'{base}_main')
        if main is None:
            for ax in axes[row]:
                ax.text(.5,.5,'Main analysis pending',ha='center',va='center',transform=ax.transAxes)
            continue
        any_main = True
        main_metrics, main_comparison, _, _ = main
        mc = main_comparison.copy();mc['control']='main';available.append(mc)
        lower, upper = [float(main_comparison.J_ratio_lo.min()),1.], [float(main_comparison.J_ratio_hi.max()),1.]
        for col, (control, title, label, color, ls, marker) in enumerate(CONTROL_CONFIG):
            ax = axes[row,col]
            plot_ratio(ax, main_comparison, r'Main ($\delta=0.20$)', '#5A416F')
            other = read_complete(ROOT/'results'/f'{base}_{control}')
            if other is not None:
                comparison = other[1]
                plot_ratio(ax, comparison, label, color, ls, marker)
                cc=comparison.copy();cc['control']=control;available.append(cc)
                lower.append(float(comparison.J_ratio_lo.min()));upper.append(float(comparison.J_ratio_hi.max()))
            else:
                ax.text(.04,.06,'Control pending',transform=ax.transAxes,color='#737B85',fontsize=9)
            ax.axhline(1., color='#343A40',linestyle=':',linewidth=1.)
            tau_axis(ax)
            ax.set_title(title,loc='left')
            ax.legend(loc='best',fontsize=8.)
            ax.text(-.16,1.07,f'({chr(97+row*3+col)})',transform=ax.transAxes,fontweight='bold',fontsize=11)
        axes[row,0].set_ylabel(base.replace('_',' ')+r': $J_\Sigma/J_N$')
        lo,hi=max(min(lower)*.85,1e-5),max(upper)*1.15
        for ax in axes[row]:
            ax.set_ylim(lo,hi)
            if hi/lo < 10:
                ax.yaxis.set_major_locator(FixedLocator([v for v in [.25,.5,.75,1,1.5,2,3,4,6,8,10] if lo<=v<=hi]))
    if not any_main:
        plt.close(fig)
        return
    if available:
        pd.concat(available,ignore_index=True).to_csv(ROOT/'results'/'control_comparison.csv',index=False)
    fig.suptitle('Robustness of the ordered-record advantage',x=.065,y=.99,ha='left',fontsize=15)
    fig.text(.065,.012,
             'Response-step control reuses the same clocks and center windows. Tie and shuffle controls refit the ordered clock.\n'
             'The shuffle control uses the same full seven-penalty grid as the main analysis.\n'
             'Bands: 95% paired temporal block-bootstrap intervals within each recording; fitted clocks held fixed.',
             fontsize=9,color='#454B54',va='bottom')
    fig.subplots_adjust(left=.085,right=.985,bottom=.16,top=.9,hspace=.43,wspace=.27)
    save_figure(fig,output,'d2_clock_controls')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'figures')
    args=parser.parse_args()
    configure()
    audit_rows=eligible_audit()
    completed=aggregate(audit_rows)
    survey_heatmap(audit_rows,completed,args.output)
    control_figure(args.output)
    print(f'Survey: {len(completed)}/{len(audit_rows)} eligible record analyses complete',flush=True)
    print('Pending: '+', '.join(row['record'] for row in audit_rows if row['record'] not in completed),flush=True)


if __name__=='__main__':
    main()
