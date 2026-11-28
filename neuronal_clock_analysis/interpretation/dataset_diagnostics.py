#!/usr/bin/env python3
"""Read-only descriptive diagnostics for the 22 retained raw record versions.

No estimator refitting, no changes to earlier results. Spatial coincidence and
short-ISI summaries are descriptive; they do not establish spike duplication,
single-neuron identity, biological mechanism, or causal drug effects.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy import sparse


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from clock_analysis import load_record, GRID16

EXCLUDE={'BIC_recordings/d1_basal.mat','BIC_recordings/d1_BIC.mat',
         'SPONT_recordings/d12_spont.mat','SPONT_recordings/d13_spont.mat',
         'SPONT_recordings/d14_spont.mat'}


def result_label(record):
    p=Path(record)
    if record=='BIC_recordings/d2_basal.mat':return 'd2_basal_main'
    if record=='BIC_recordings/d2_BIC.mat':return 'd2_BIC_main'
    return f'screen_{p.parent.name.split("_")[0].lower()}_{p.stem}'


def discrete_mi(a,b,nlabels=16):
    joint=np.bincount(a*nlabels+b,minlength=nlabels*nlabels).reshape(nlabels,nlabels).astype(float)
    joint/=joint.sum()
    expected=joint.sum(axis=1)[:,None]*joint.sum(axis=0)[None,:]
    valid=joint>0
    return float(np.sum(joint[valid]*np.log2(joint[valid]/expected[valid])))


def spatial_coincidence(frame,channel,counts):
    codes=np.sort(frame.astype(np.int64)*4096+channel)
    ids=codes%4096
    row,col=ids//64,ids%64
    involved=np.zeros(len(codes),dtype=bool)
    undirected_pairs=0
    null_count_products=0.
    grid_counts=counts.reshape(64,64)
    for dr,dc in [(0,1),(1,-1),(1,0),(1,1)]:
        valid=(row+dr>=0)&(row+dr<64)&(col+dc>=0)&(col+dc<64)
        original=np.flatnonzero(valid)
        targets=codes[valid]+dr*64+dc
        found=np.searchsorted(codes,targets)
        hit=(found<len(codes))&(codes[np.minimum(found,len(codes)-1)]==targets)
        involved[original[hit]]=True;involved[found[hit]]=True
        undirected_pairs+=int(hit.sum())
        rr,cc=np.indices((64,64));vv=(rr+dr<64)&(cc+dc>=0)&(cc+dc<64)
        null_count_products+=float(np.sum(grid_counts[rr[vv],cc[vv]]*grid_counts[rr[vv]+dr,cc[vv]+dc]))
    _,multiplicity=np.unique(frame,return_counts=True)
    possible=int(np.sum(multiplicity.astype(np.int64)*(multiplicity-1)))
    observed_probability=2*undirected_pairs/possible if possible else 0.
    null_probability=2*null_count_products/(len(frame)*(len(frame)-1))
    return {'fraction_events_with_same_frame_8neighbor':float(involved.mean()),
            'same_frame_undirected_8neighbor_pairs':undirected_pairs,
            'same_frame_pair_neighbor_probability':observed_probability,
            'global_permutation_pair_neighbor_probability':null_probability,
            'same_frame_neighbor_enrichment':observed_probability/null_probability if null_probability else None}


def diagnose(path):
    record=load_record(path)
    name=record.name
    fs=record.fs;duration=(record.stop-record.start)/fs
    frame=record.frame;channel=record.channel
    counts=np.bincount(channel,minlength=4096).astype(np.float64)
    positive=counts[counts>0];p=positive/positive.sum()
    rates=counts/duration
    source_keep=(rates>=.1)&(rates<=15.)
    source_high=rates>15.
    source_low=(rates>0)&(rates<.1)
    _,multiplicity=np.unique(frame,return_counts=True)
    result={'record':name,'duration_s':duration,'sampling_frequency_hz':fs,
            'events':int(len(frame)),'mean_rate_per_s':len(frame)/duration,
            'active_electrodes':int(len(positive)),'fraction_array_active':len(positive)/4096,
            'effective_electrodes_entropy':float(np.exp(-np.sum(p*np.log(p)))),
            'effective_electrodes_simpson':float(1/np.sum(p*p)),
            'maximum_electrode_event_share':float(positive.max()/len(frame)),
            'top_41_electrodes_event_share':float(np.sort(counts)[-41:].sum()/len(frame)),
            'median_events_per_active_electrode':float(np.median(positive)),
            'adjacent_same_frame_fraction':float((len(frame)-len(multiplicity))/(len(frame)-1)),
            'events_in_non_singleton_frames_fraction':float(multiplicity[multiplicity>1].sum()/len(frame)),
            'max_frame_multiplicity':int(multiplicity.max())}
    result.update({
        'source_rate_filter_lower_hz':.1,'source_rate_filter_upper_hz':15.,
        'source_rate_filter_kept_electrodes':int(source_keep.sum()),
        'source_rate_filter_kept_events':int(counts[source_keep].sum()),
        'source_rate_filter_kept_event_fraction':float(counts[source_keep].sum()/len(frame)),
        'source_rate_filter_kept_total_rate_per_s':float(counts[source_keep].sum()/duration),
        'source_rate_filter_high_electrodes':int(source_high.sum()),
        'source_rate_filter_high_events':int(counts[source_high].sum()),
        'source_rate_filter_high_event_fraction':float(counts[source_high].sum()/len(frame)),
        'source_rate_filter_low_electrodes':int(source_low.sum()),
        'source_rate_filter_low_events':int(counts[source_low].sum()),
        'source_rate_filter_low_event_fraction':float(counts[source_low].sum()/len(frame))})
    for threshold in [10,100,1000]:result[f'electrodes_with_at_least_{threshold}_events']=int((counts>=threshold).sum())
    t=frame/fs
    for width in [.05,.4,1.,5.,30.]:
        nfull=int(np.floor(duration/width+1e-9))
        bin_index=np.floor((t-record.start/fs)/width).astype(np.int64)
        n=np.bincount(bin_index[bin_index<nfull],minlength=nfull)
        mean=float(n.mean());var=float(n.var(ddof=1))
        tag=f'{width:g}s'
        result[f'count_cv_{tag}']=float(np.sqrt(var)/mean)
        result[f'count_fano_{tag}']=var/mean
        result[f'empty_bin_fraction_{tag}']=float((n==0).mean())
        top=max(1,int(np.ceil(.01*len(n))))
        result[f'event_share_top1percent_timebins_{tag}']=float(np.sort(n)[-top:].sum()/n.sum())
    # Descriptive coarse temporal redistribution, not a stationarity hypothesis test.
    block=np.minimum(((t-record.start/fs)/duration*5).astype(int),4)
    blockcounts=np.bincount(block,minlength=5)
    result['events_per_temporal_fifth']=blockcounts.tolist()
    result['largest_temporal_fifth_event_share']=float(blockcounts.max()/blockcounts.sum())
    result['temporal_fifth_rate_max_min_ratio']=float(blockcounts.max()/blockcounts.min())
    # Per-electrode ISI at native resolution: a diagnostic of observation channels.
    sorted_by_channel=np.lexsort((frame,channel))
    c=channel[sorted_by_channel];f=frame[sorted_by_channel]
    diffs=np.diff(f)[np.diff(c)==0]/fs
    result['within_electrode_isi_pairs']=int(len(diffs))
    for ms in [1,2,5]:result[f'within_electrode_isi_below_{ms}ms_fraction']=float(np.mean(diffs<ms/1000))
    result.update(spatial_coincidence(frame,channel,counts))
    seq=GRID16[channel]
    for lag in [1,8,32,128,512]:
        a,b=seq[:-lag],seq[lag:]
        untied=frame[lag:]>frame[:-lag]
        result[f'grid16_pair_MI_lag{lag}_bits']=discrete_mi(a,b)
        result[f'grid16_pair_MI_lag{lag}_distinct_frame_bits']=discrete_mi(a[untied],b[untied])
        result[f'lag{lag}_same_frame_pair_fraction']=float(1-untied.mean())
    label=result_label(name)
    comparison=pd.read_csv(ROOT/'results'/label/'comparison.csv')
    metrics=pd.read_csv(ROOT/'results'/label/'metrics.csv')
    for _,row in comparison.iterrows():
        result[f'J_ratio_tau_{row.nominal_tau:g}']=float(row.J_ratio_Sigma_over_N)
    result['maximum_heldout_relative_bias']=float(metrics.relative_bias.abs().max())
    result['minimum_heldout_slope']=float(metrics.response_slope.min())
    result['maximum_heldout_slope']=float(metrics.response_slope.max())
    return result


def main():
    output=Path(__file__).resolve().parent
    results=[];started=time.monotonic()
    for path in sorted((ROOT/'raw').rglob('*.mat')):
        name=str(path.relative_to(ROOT/'raw'))
        if name in EXCLUDE:continue
        result=diagnose(path);results.append(result)
        print(name,'rate',round(result['mean_rate_per_s'],1),'active',result['active_electrodes'],
              'neighbor_same_frame',round(result['fraction_events_with_same_frame_8neighbor'],3),
              'neighbor_enrichment',round(result['same_frame_neighbor_enrichment'],1),flush=True)
        (output/'dataset_diagnostics.json').write_text(json.dumps({'records':results,'elapsed_s':time.monotonic()-started},indent=2))
    pd.DataFrame(results).to_csv(output/'dataset_diagnostics.csv',index=False)
    filter_columns=['record','duration_s','events','active_electrodes']+[k for k in results[0] if k.startswith('source_rate_filter_')]
    pd.DataFrame(results)[filter_columns].to_csv(output/'source_rate_filter_retention.csv',index=False)
    print('FINISHED',len(results),'records',round(time.monotonic()-started,1),'seconds',flush=True)


if __name__=='__main__':
    main()
