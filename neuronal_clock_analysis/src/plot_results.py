#!/usr/bin/env python3
"""Plot fixed-time neural clock results without re-estimating any statistics.

Inputs are metrics.csv, comparison.csv, and fold_metrics.csv produced by
clock_analysis.py. The plotted J is achieved response-normalized precision;
it is not labelled as exact Fisher information. Error bands are the stored
within-record temporal block-bootstrap intervals for fixed fitted clocks.

Usage:
    python src/plot_results.py
    python src/plot_results.py --runs d2_basal_main d2_BIC_main
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'N': '#2467A8', 'Sigma': '#D46B2C'}
LABELS = {'N': r'$N$ only', 'Sigma': r'$\Sigma$ (counts + order)'}
MARKERS = {'N': 'o', 'Sigma': 's'}
TAU_TICKS = np.array([.05, .1, .2, .4, .8, 1.6])


def configure():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 11,
        'axes.linewidth': .8,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'legend.frameon': False,
        'lines.linewidth': 1.7,
        'lines.markersize': 4.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.dpi': 200,
        'figure.facecolor': 'white',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


def name_for_run(run):
    if 'basal' in run:
        return 'd2 basal'
    if 'BIC' in run:
        return 'd2 BIC'
    return run.replace('_', ' ')


def save_figure(fig, stem, output):
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(output/f'{stem}.{ext}', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def tau_axis(ax):
    ax.set_xscale('log', base=2)
    ax.xaxis.set_major_locator(FixedLocator(TAU_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax.minorticks_off()
    ax.set_xlabel(r'True duration $\tau$ (s)')
    ax.grid(axis='y', color='#DADDE1', linewidth=.6, alpha=.65)
    ax.set_axisbelow(True)


def panel_tag(ax, text):
    ax.text(-.18, 1.07, text, transform=ax.transAxes, fontsize=11, fontweight='bold')


def bands(ax, metrics, column, low=None, high=None, offset=0.):
    for model in ('N', 'Sigma'):
        g = metrics[metrics.model.eq(model)].sort_values('tau')
        x, y = g.tau.to_numpy(), g[column].to_numpy()+offset
        ax.plot(x, y, marker=MARKERS[model], color=COLORS[model], label=LABELS[model])
        if low and high and low in g and high in g:
            ax.fill_between(x, g[low].to_numpy()+offset, g[high].to_numpy()+offset,
                            color=COLORS[model], alpha=.14, linewidth=0.)
    tau_axis(ax)


def calibration_panel(ax, metrics, title='Mean calibration'):
    bands(ax, metrics, 'relative_bias', 'relative_bias_lo', 'relative_bias_hi', offset=1.)
    ax.axhline(1., color='#343A40', linestyle='--', linewidth=1.)
    ax.set_ylabel(r'Mean readout / true duration')
    ax.set_title(title, loc='left')
    values=np.r_[1., metrics.relative_bias_lo.to_numpy()+1., metrics.relative_bias_hi.to_numpy()+1.]
    span=max(np.ptp(values), .04)
    ax.set_ylim(values.min()-.12*span, values.max()+.12*span)


def response_panel(ax, metrics):
    bands(ax, metrics, 'response_slope', 'response_slope_lo', 'response_slope_hi')
    ax.axhline(1., color='#343A40', linestyle='--', linewidth=1.)
    ax.set_ylabel(r'Readout response $\partial_\tau\langle\hat\tau\rangle$')
    ax.set_title('Measured response', loc='left')


def variance_panel(ax, metrics):
    bands(ax, metrics, 'variance', 'variance_lo', 'variance_hi')
    ax.set_yscale('log')
    ax.set_ylabel(r'Readout variance (s$^2$)')
    ax.set_title('Prediction fluctuations', loc='left')


def information_panel(ax, metrics):
    bands(ax, metrics, 'J', 'J_lo', 'J_hi')
    ax.set_yscale('log')
    ax.set_ylabel(r'$J=\tau^2 (\partial_\tau\langle\hat\tau\rangle)^2/\mathrm{Var}[\hat\tau]$')
    ax.set_title('Achieved timing information', loc='left')


def comparison_panel(ax, comparison):
    g=comparison.sort_values('tau')
    x=g.tau.to_numpy()
    ax.axhline(1.,color='#343A40',linestyle='--',linewidth=1.)
    ax.fill_between(x,g.J_ratio_lo.to_numpy(),g.J_ratio_hi.to_numpy(),
                    color='#5A416F',alpha=.16,linewidth=0.)
    ax.plot(x,g.J_ratio_Sigma_over_N,marker='o',color='#5A416F',label=r'$J_\Sigma/J_N$')
    ax.plot(x,g.variance_ratio_N_over_Sigma,marker='^',color='#858C95',linestyle=':',
            label=r'$\mathrm{Var}[\hat\tau_N]/\mathrm{Var}[\hat\tau_\Sigma]$')
    ax.set_ylabel('Ordered / count timing precision')
    ax.set_title('Advantage of ordered records',loc='left')
    tau_axis(ax)
    ax.set_yscale('log')
    lo=min(g.J_ratio_lo.min(),g.variance_ratio_N_over_Sigma.min(),1.)
    hi=max(g.J_ratio_hi.max(),g.variance_ratio_N_over_Sigma.max(),1.)
    ax.set_ylim(max(lo*.85,1e-5),hi*1.18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}'))
    if hi/lo<5:
        ticks=[t for t in [.25,.5,.75,1,1.25,1.5,2,2.5,3,4,5] if lo*.85<=t<=hi*1.18]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.legend(loc='best',fontsize=8.)


def fold_panel(ax, folds):
    p=folds.pivot(index=['fold','tau'],columns='model',values='J').reset_index()
    palette=plt.get_cmap('viridis')
    for idx,(fold,g) in enumerate(p.groupby('fold')):
        g=g.sort_values('tau')
        ax.plot(g.tau,g.Sigma/g.N,marker='.',color=palette(.1+.8*idx/max(p.fold.nunique()-1,1)),
                linewidth=1.15,alpha=.85,label=f'Block {int(fold)+1}')
    ax.axhline(1.,color='#343A40',linestyle='--',linewidth=1.)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}'))
    tau_axis(ax)
    ax.set_ylabel(r'$J_\Sigma/J_N$ in each held-out block')
    ax.set_title('Variation across recording time',loc='left')
    ax.legend(ncol=2,fontsize=8.)


def individual_summary(run, metrics, comparison, folds, output):
    fig,axes=plt.subplots(2,3,figsize=(12.5,7.3))
    calibration_panel(axes[0,0],metrics)
    response_panel(axes[0,1],metrics)
    variance_panel(axes[0,2],metrics)
    information_panel(axes[1,0],metrics)
    comparison_panel(axes[1,1],comparison)
    fold_panel(axes[1,2],folds)
    axes[0,0].legend(loc='best')
    for tag,ax in zip('abcdef',axes.ravel()):
        panel_tag(ax,f'({tag})')
    fig.suptitle(f'{name_for_run(run)}: fixed-duration calibrated clocks',x=.075,y=.99,ha='left',fontsize=15)
    fig.text(.075,.015,
             'Shading: 95% temporal block-bootstrap intervals within this recording; fitted clocks held fixed.\n'
             'All clocks read event labels only. Physical timestamps define calibration labels and validation windows.',
             fontsize=9,color='#454B54',va='bottom')
    fig.subplots_adjust(left=.085,right=.985,bottom=.16,top=.9,hspace=.5,wspace=.39)
    save_figure(fig,f'{run}_summary',output)


def combined_summary(data, output):
    n=len(data)
    fig,axes=plt.subplots(n,4,figsize=(15,3.45*n+1),squeeze=False)
    for row,(run,metrics,comparison,folds) in enumerate(data):
        calibration_panel(axes[row,0],metrics,title=f'{name_for_run(run)}: mean calibration')
        response_panel(axes[row,1],metrics)
        variance_panel(axes[row,2],metrics)
        comparison_panel(axes[row,3],comparison)
        axes[row,0].legend(loc='best',fontsize=8.)
        for col in range(4):
            panel_tag(axes[row,col],f'({chr(97+row*4+col)})')
    fig.suptitle('Counts and ordered event records as clocks',x=.06,y=.99,ha='left',fontsize=16)
    fig.text(.06,.015,
             'Fixed physical observation windows; five temporal holdouts per recording.\n'
             'Bands are within-record 95% temporal block-bootstrap intervals. J includes the measured response correction.',
             fontsize=9,color='#454B54',va='bottom')
    fig.subplots_adjust(left=.065,right=.985,bottom=.15,top=.90,hspace=.48,wspace=.43)
    save_figure(fig,'d2_clock_comparison',output)


def rate_drift(output):
    path=ROOT/'audit'/'d2_rate_drift.json'
    if not path.exists():return
    data=json.loads(path.read_text())
    fig,axes=plt.subplots(2,1,figsize=(10,5.5),sharex=True)
    for ax,filename,color in zip(axes,('d2_basal.mat','d2_BIC.mat'),('#2467A8','#D46B2C')):
        counts=np.asarray(data[filename]['30_second_counts'])
        times=np.arange(len(counts))*30+15
        for edge in range(0,901,180):
            ax.axvspan(max(0,edge-9),min(900,edge+9),color='#969DA6',alpha=.15,linewidth=0.)
            if edge not in (0,900):ax.axvline(edge,color='#969DA6',linestyle=':',linewidth=.8)
        ax.plot(times,counts/30,marker='o',color=color,linewidth=1.7)
        ax.axhline(counts.sum()/900,color=color,linestyle='--',linewidth=1.,alpha=.8)
        ax.set_ylabel('Spike events / second')
        ax.set_title(filename.replace('.mat','').replace('_',' '),loc='left')
        ax.grid(axis='y',color='#DADDE1',linewidth=.6,alpha=.65)
    axes[-1].set_xlabel('Position in original recording (s)')
    axes[-1].set_xlim(0,900)
    axes[-1].set_xticks(np.arange(0,901,180))
    fig.suptitle('Activity varies across the recordings',x=.09,y=.99,ha='left',fontsize=15)
    fig.text(.09,.01,'Each point averages 30 s. Dotted lines: temporal block boundaries; gray bands: 9 s excluded margins.',
             fontsize=9,color='#454B54')
    fig.subplots_adjust(left=.10,right=.985,bottom=.14,top=.9,hspace=.35)
    save_figure(fig,'d2_recording_activity',output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='+',default=['d2_basal_main','d2_BIC_main'])
    parser.add_argument('--output',type=Path,default=ROOT/'figures')
    args=parser.parse_args()
    configure()
    data=[]
    for run in args.runs:
        directory=ROOT/'results'/run
        required=[directory/f for f in ('metrics.csv','comparison.csv','fold_metrics.csv')]
        if not all(p.exists() for p in required):
            print(f'Skipping incomplete run: {run}',flush=True)
            continue
        metrics,comparison,folds=[pd.read_csv(p) for p in required]
        individual_summary(run,metrics,comparison,folds,args.output)
        data.append((run,metrics,comparison,folds))
        print(f'Plotted {run}',flush=True)
    if data:
        combined_summary(data,args.output)
    rate_drift(args.output)


if __name__=='__main__':
    main()
