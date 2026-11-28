"""Plot the delivered raw-versus-published-filter comparison table."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT/'raw_vs_published_filter.csv')
plt.rcParams.update({'font.size':11,'axes.labelsize':12,'axes.titlesize':13,
                     'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
fig, axes = plt.subplots(1, 2, figsize=(10.9,4.6), sharey=True)
for ax, condition in zip(axes, ['basal','BIC']):
    for selection, color, marker, label in [
        ('all_detected_channels','#73558c','o','All detected channels'),
        ('published_rate_filter','#16807e','s','Published rate filter (0.1–15 Hz)')]:
        values = data[(data.condition==condition)&(data.selection==selection)]
        x = np.arange(len(values))
        ax.plot(x,values.J_ratio,color=color,marker=marker,lw=2,label=label)
        ax.fill_between(x,values.J_ratio_lo,values.J_ratio_hi,color=color,alpha=.14,lw=0)
    ax.axhline(1,color='#555555',ls='--',lw=1.1)
    ax.set_xticks(np.arange(6),['0.05','0.1','0.2','0.4','0.8','1.6'])
    ax.set_xlabel(r'Observation duration $\tau$ (s)')
    ax.set_title('d2 '+condition)
    ax.grid(axis='y',alpha=.2)
    ax.set_ylim(.65,4.05)
axes[0].set_ylabel(r'Order-to-count information ratio $J_\Sigma/J_N$')
axes[0].legend(frameon=False,loc='upper left',fontsize=9)
fig.suptitle('Large timing gains depend on electrode selection',fontsize=16,y=.98)
fig.text(.085,.028,'Same calibration protocol and temporal holdouts. Bands: pointwise 95% temporal-block bootstrap intervals.',fontsize=9,color='#555555')
fig.tight_layout(rect=[.02,.075,1,.94])
for suffix in ['png','pdf','svg']:
    fig.savefig(ROOT/f'quality_filter_comparison.{suffix}',dpi=190,bbox_inches='tight')
