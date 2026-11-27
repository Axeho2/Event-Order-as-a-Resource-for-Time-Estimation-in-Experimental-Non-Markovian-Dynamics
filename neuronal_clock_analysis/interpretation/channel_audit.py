#!/usr/bin/env python3
"""Read-only per-channel audit of concentration and native-resolution intervals."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import loadmat
from scipy.stats import pearsonr,spearmanr

ROOT=Path(__file__).resolve().parents[1]
RECORDS=['BIC_recordings/d2_basal.mat','BIC_recordings/d2_BIC.mat',
         'BIC_recordings/d3_basal.mat','BIC_recordings/d3_BIC.mat',
         'BIC_recordings/d4_basal.mat','BIC_recordings/d4_BIC.mat',
         'SPONT_recordings/d6_spont.mat','SPONT_recordings/d9_spont.mat']
QUANTILES=[0,.01,.05,.25,.5,.75,.95,.99,1]


def main():
    output=Path(__file__).resolve().parent
    summaries=[];channelrows=[];countvectors={}
    for name in RECORDS:
        d=loadmat(ROOT/'raw'/name,squeeze_me=True)
        fs=float(d['SamplingFrequency']);duration=float(d['StopFrame']-d['StartFrame'])/fs
        all_intervals=[];counts=np.zeros(4096,dtype=np.int64);frame_run_events=0
        local=[]
        for key,v in d.items():
            m=re.match(r'^Ch(\d+)_(\d+)$',key)
            if not m or not sparse.issparse(v):continue
            row,col=map(int,m.groups());cid=(row-1)*64+col-1
            coo=v.tocoo();frames=np.sort(coo.row[coo.data!=0].astype(np.int64))
            counts[cid]=len(frames)
            diffs=np.diff(frames)
            all_intervals.append(diffs)
            inrun=np.zeros(len(frames),dtype=bool)
            if len(diffs):
                inrun[:-1]|=diffs==1;inrun[1:]|=diffs==1
            frame_run_events+=int(inrun.sum())
            rr={'record':name,'channel':f'Ch{row:02d}_{col:02d}','row':row,'column':col,
                'count':int(len(frames)),'rate_per_s':len(frames)/duration,
                'minimum_isi_frames':int(diffs.min()) if len(diffs) else None,
                'median_isi_frames':float(np.median(diffs)) if len(diffs) else None,
                'fraction_isi_lt_1ms':float(np.mean(diffs/fs<.001)) if len(diffs) else None,
                'fraction_isi_lt_2ms':float(np.mean(diffs/fs<.002)) if len(diffs) else None,
                'fraction_isi_lt_3ms':float(np.mean(diffs/fs<.003)) if len(diffs) else None,
                'events_in_consecutive_frame_runs':int(inrun.sum())}
            local.append(rr)
        local=sorted(local,key=lambda x:x['count'],reverse=True)
        channelrows.extend(local)
        intervals=np.concatenate(all_intervals)
        countvectors[name]=counts
        order=np.argsort(counts)[::-1]
        metadata={k:np.asarray(v).tolist() for k,v in d.items() if not k.startswith('_') and not k.startswith('Ch')}
        summary={'record':name,'duration_s':duration,'sampling_frequency_hz':fs,'events':int(counts.sum()),
            'active_electrodes':int((counts>0).sum()),
            'mat_header':d['__header__'].decode(errors='replace'),
            'nonchannel_metadata':metadata,
            'isi_quantile_probabilities':QUANTILES,
            'isi_frame_quantiles':np.quantile(intervals,QUANTILES).tolist(),
            'isi_ms_quantiles':(1000*np.quantile(intervals,QUANTILES)/fs).tolist(),
            'minimum_isi_frames':int(intervals.min()),
            'isi_frames_1_to_64_counts':np.bincount(intervals,minlength=65)[1:65].tolist(),
            'fraction_isi_lt_1ms':float(np.mean(intervals/fs<.001)),
            'fraction_isi_lt_2ms':float(np.mean(intervals/fs<.002)),
            'fraction_isi_lt_3ms':float(np.mean(intervals/fs<.003)),
            'events_in_consecutive_frame_runs':frame_run_events,
            'fraction_events_in_consecutive_frame_runs':frame_run_events/counts.sum(),
            'top32_channels':local[:32]}
        for k in [1,5,10,32,41]:summary[f'top{k}_event_share']=float(counts[order[:k]].sum()/counts.sum())
        for ms in [1,2,3]:
            eligible=[x for x in local if x['minimum_isi_frames'] is not None]
            summary[f'channels_with_any_isi_below_{ms}ms']=sum(x['minimum_isi_frames']/fs<ms/1000 for x in eligible)
        summaries.append(summary)
    a=countvectors['BIC_recordings/d2_basal.mat'];b=countvectors['BIC_recordings/d2_BIC.mat']
    comparison={'all4096_count_Pearson_r':float(pearsonr(a,b).statistic),
                'all4096_count_Spearman_r':float(spearmanr(a,b).statistic),
                'top_basal32_channels_fraction_of_BIC_events':float(b[np.argsort(a)[-32:]].sum()/b.sum()),
                'top_BIC32_channels_fraction_of_basal_events':float(a[np.argsort(b)[-32:]].sum()/a.sum())}
    for k in [5,10,32,41]:comparison[f'top{k}_set_overlap_count']=len(set(np.argsort(a)[-k:])&set(np.argsort(b)[-k:]))
    result={'records':summaries,'d2_basal_vs_BIC_count_comparison':comparison,
            'interpretation_limits':[
                'MAT header dates are file creation/export dates, not verified acquisition times.',
                'Different exact lower ISI cutoffs are evidence of different recorded point-process statistics; acquisition/detection deadtime is a hypothesis to verify from provenance.',
                'High rates and short intervals on an electrode do not by themselves distinguish multiunit activity, genuine bursts, detector effects, or noise.',
                'No refitting, event deletion, or changing of previously reported clocks was performed.'
            ]}
    (output/'channel_audit.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame(channelrows).to_csv(output/'channel_audit_all_electrodes.csv',index=False)
    rows=[]
    for x in summaries:
        rows.append({k:v for k,v in x.items() if not isinstance(v,(list,dict))})
    pd.DataFrame(rows).to_csv(output/'channel_audit_summary.csv',index=False)
    print(pd.DataFrame(rows)[['record','top1_event_share','top5_event_share','top10_event_share','top32_event_share','minimum_isi_frames','fraction_isi_lt_2ms','fraction_events_in_consecutive_frame_runs']].to_string(index=False))
    print(json.dumps(comparison,indent=2))


if __name__=='__main__':main()
