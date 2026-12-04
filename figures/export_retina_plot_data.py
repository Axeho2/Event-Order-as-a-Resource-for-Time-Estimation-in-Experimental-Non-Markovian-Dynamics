#!/usr/bin/env python3
"""Export the PGFPlots tables for Fig. 2 from the saved numerical results.
The included .dat files are the archived tables used for the manuscript PDFs.
All ratios and intervals are calculated by the original analysis; the only
new statistical operations here are grouping, medians, quartiles, and fixed-bin histograms.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'data'; OUT.mkdir(exist_ok=True)
R=ROOT/'pipeline'/'results'

def save(df,name):
    df.to_csv(OUT/name,sep='\t',index=False,float_format='%.12g')

def histogram(pred,tau,edges,name):
    q=pred
    result={'t':edges}
    for model,short in [('N','N'),('Sigma','Sigma')]:
        y=q[q.model==model].prediction.to_numpy()
        assert y.size>0 and np.isfinite(y).all()
        assert y.min()>=edges[0] and y.max()<=edges[-1]
        density,_=np.histogram(y,bins=edges,density=True)
        result[short]=np.r_[density,0]
        assert abs(np.dot(density,np.diff(edges))-1)<1e-10
        print(name,model,'n=',y.size,'mean=',y.mean(),'sd=',y.std(ddof=1))
    save(pd.DataFrame(result),name)

allr=pd.read_csv(R/'summary'/'all_comparisons.csv')
main=allr[allr.run=='main'].copy()
shuffle=allr[allr.run=='shuffle'].copy()
assert len(main)==len(shuffle)==174
assert main.record_id.nunique()==29
for g,short,n in [('WT','wt',17),('Beta2KO','ko',12)]:
    q=main[main.genotype==g]; qs=shuffle[shuffle.genotype==g]
    assert q.record_id.nunique() == n and qs.record_id.nunique() == n
    # Across-record quartiles (not confidence intervals for the median).
    a = q.groupby('tau').J_ratio.quantile([.25,.5,.75]).unstack()
    b = qs.groupby('tau').J_ratio.quantile([.25,.5,.75]).unstack().reindex(a.index)
    iqr = pd.DataFrame({'tau':a.index, 'median':a[.5].to_numpy(),
        'q25':a[.25].to_numpy(), 'q75':a[.75].to_numpy(),
        'shuffled':b[.5].to_numpy(), 'shuffled_q25':b[.25].to_numpy(),
        'shuffled_q75':b[.75].to_numpy()})
    # Preserve the four-significant-digit shuffled quartile endpoints used in the manuscript.
    for col in ('shuffled_q25', 'shuffled_q75'):
        iqr[col] = iqr[col].map(lambda x: float(f'{x:.4g}'))
    for mid,lo,hi in [('median','q25','q75'), ('shuffled','shuffled_q25','shuffled_q75')]:
        iqr[mid+'_minus'] = iqr[mid]-iqr[lo]
        iqr[mid+'_plus'] = iqr[hi]-iqr[mid]
    save(iqr,f'retina_{short}_quartiles.dat')

    save(q[np.isclose(q.tau,8)][['figure_label','J_N','J_Sigma','J_ratio','J_ratio_lo','J_ratio_hi']],f'retina_{short}_8s.dat')

example='Beta2KO_Dorsal_2008-06-06-0'
pred=pd.read_csv(OUT/'retina_example_estimates_8s.csv')
histogram(pred,8,np.arange(0,14.5,.5),'retina_example_hist.dat')

