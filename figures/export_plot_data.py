#!/usr/bin/env python3
"""Export the PGFPlots tables for manuscript Figs. 2 and 3 after the analysis.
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
R=ROOT/'stafford2009_clock_analysis'/'results'
C=ROOT/'neuronal_clock_analysis'

def save(df,name):
    df.to_csv(OUT/name,sep='\t',index=False,float_format='%.12g')

def histogram(pred,tau,edges,name):
    q=pred[(pred.branch==0)&np.isclose(pred.nominal_tau,tau)]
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
pred=pd.read_csv(R/'main'/example/'predictions.csv.gz')
histogram(pred,8,np.arange(0,14.5,.5),'retina_example_hist.dat')

post=json.loads((C/'audit'/'posthoc_order_contributions.json').read_text())
groups=pd.read_json(C/'audit'/'posthoc_recurrence_rate_groups.json')
rec=[]; high=[]
for x,(condition,tag) in enumerate([('basal','basal'),('BIC','bic')],1):
    label=f'd2_{condition}_main'
    real=pd.read_csv(C/'results'/label/'comparison.csv').sort_values('duration_index')
    shuf=pd.read_csv(C/'results'/f'd2_{condition}_shuffled_fullgrid'/'comparison.csv').sort_values('duration_index')
    assert np.allclose(real.tau,shuf.tau)
    rows=pd.DataFrame({'tau':real.nominal_tau,'actual_tau':real.tau,'eta':real.J_ratio_Sigma_over_N,
        'eta_lo':real.J_ratio_lo,'eta_hi':real.J_ratio_hi,'shuffled':shuf.J_ratio_Sigma_over_N.to_numpy(),
        'shuffled_lo':shuf.J_ratio_lo.to_numpy(),'shuffled_hi':shuf.J_ratio_hi.to_numpy()})
    for col,lo,hi in [('eta','eta_lo','eta_hi'),('shuffled','shuffled_lo','shuffled_hi')]:
        rows[col+'_minus']=rows[col]-rows[lo]; rows[col+'_plus']=rows[hi]-rows[col]
    save(rows,f'culture_{tag}_eta.dat')
    met=pd.read_csv(C/'results'/label/'metrics.csv')
    p=met.pivot(index='nominal_tau',columns='model',values=['J','J_lo','J_hi']).sort_index()
    d=pd.DataFrame({'tau':p.index})
    for m in ['N','Sigma']:
        d[m]=p[('J',m)].to_numpy(); d[m+'_minus']=(p[('J',m)]-p[('J_lo',m)]).to_numpy();d[m+'_plus']=(p[('J_hi',m)]-p[('J',m)]).to_numpy()
    r=next(z for z in post if z['run']==label and np.isclose(z['tau'],1.6,rtol=1e-3))
    g=groups[(groups.record==f'BIC_recordings/d2_{condition}.mat')&(groups.group=='above_15Hz')].iloc[0]
    rec.append({'condition':x,'N':r['J_N'],'Sigma':r['J_Sigma'],'noRec':r['family']['repeat']['J_without_fixed_coefficient_family'],
                'N_minus':d.N_minus.iloc[-1],'N_plus':d.N_plus.iloc[-1], 'Sigma_minus':d.Sigma_minus.iloc[-1],'Sigma_plus':d.Sigma_plus.iloc[-1]})
    high.append({'condition':x,'events':100*g.raw_event_fraction,'rate':100*g.recurrence_response_fraction,'n_channels':g.n_channels})
save(pd.DataFrame(rec),'culture_recurrence.dat');save(pd.DataFrame(high),'culture_high_rate.dat')
print(pd.DataFrame(rec));print(pd.DataFrame(high))

