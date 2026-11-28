#!/usr/bin/env python3
"""Audit original Dryad sparse electrode MAT files without altering them."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
from scipy.io import loadmat
from scipy.sparse import issparse


CHANNEL = re.compile(r"^Ch(\d+)_(\d+)$")


def audit_one(path, raw_root):
    d = loadmat(path, squeeze_me=True, struct_as_record=False)
    frames, channels = [], []
    stored = explicit_zero = sparse_channels = empty_nonsparse = 0
    invalid_channels = []
    lengths = []
    values = set()
    for name, value in d.items():
        m = CHANNEL.match(name)
        if not m:
            continue
        row, col = map(int, m.groups())
        if not (1 <= row <= 64 and 1 <= col <= 64):
            invalid_channels.append(name)
        channel_id = (row - 1) * 64 + (col - 1)
        if issparse(value):
            sparse_channels += 1
            coo = value.tocoo()
            lengths.append(int(value.shape[0]))
            stored += coo.nnz
            valid = coo.data != 0
            explicit_zero += int((~valid).sum())
            values.update(np.unique(coo.data[valid]).astype(float).tolist())
            frames.append(coo.row[valid].astype(np.int64))
            channels.append(np.full(valid.sum(), channel_id, dtype=np.int32))
        elif np.size(value) == 0:
            empty_nonsparse += 1
        else:
            raise ValueError(f"Unexpected dense channel {name} in {path}")
    frame = np.concatenate(frames)
    channel = np.concatenate(channels)
    codes = np.sort(frame * 4096 + channel.astype(np.int64))
    frame_sorted = codes // 4096
    unique_frames, counts = np.unique(frame_sorted, return_counts=True)
    unique_codes = np.unique(codes)
    fs = float(d['SamplingFrequency']) if 'SamplingFrequency' in d else None
    start = float(d['StartFrame']) if 'StartFrame' in d else None
    stop = float(d['StopFrame']) if 'StopFrame' in d else None
    duration = (stop - start)/fs if fs is not None and start is not None and stop is not None else None
    summary = {
        'record': str(path.relative_to(raw_root)),
        'sha256_mat': hashlib.sha256(path.read_bytes()).hexdigest(),
        'sha256_sorted_event_codes': hashlib.sha256(codes.astype('<i8').tobytes()).hexdigest(),
        'format': 'per-electrode sparse column vectors',
        'channel_id_convention': '(row-1)*64+(column-1), zero-based',
        'frame_index_convention': 'zero-based scipy sparse row; timestamp = frame / SamplingFrequency',
        'sampling_frequency_hz': fs,
        'start_frame': start,
        'stop_frame': stop,
        'duration_seconds': duration,
        'physical_seconds_metadata_available': duration is not None,
        'sparse_channel_variables': sparse_channels,
        'empty_dense_channel_variables': empty_nonsparse,
        'active_channels': int(np.unique(channel).size),
        'invalid_channel_names': invalid_channels,
        'stored_sparse_elements': stored,
        'explicit_zero_elements_removed': explicit_zero,
        'nonzero_spike_events': int(frame.size),
        'unique_channel_frame_events': int(unique_codes.size),
        'duplicate_channel_frame_entries': int(frame.size-unique_codes.size),
        'unique_nonzero_values_count': len(values),
        'minimum_nonzero_value': min(values),
        'maximum_nonzero_value': max(values),
        'nonzero_values_preview': sorted(values) if len(values)<=12 else sorted(values)[:6]+sorted(values)[-6:],
        'minimum_sparse_length': min(lengths),
        'maximum_sparse_length': max(lengths),
        'number_of_sparse_lengths': len(set(lengths)),
        'minimum_event_frame': int(frame.min()),
        'maximum_event_frame': int(frame.max()),
        'events_outside_declared_range': int(((frame < start) | (frame >= stop)).sum()) if start is not None and stop is not None else None,
        'occupied_frames': int(unique_frames.size),
        'adjacent_tied_event_fraction': float((frame.size-unique_frames.size)/(frame.size-1)) if frame.size>1 else None,
        'fraction_events_in_tied_frames': float(counts[counts>1].sum()/frame.size),
        'max_events_per_frame': int(counts.max()),
        'mean_events_per_second': float(frame.size/duration) if duration is not None else None,
    }
    if duration is not None:
        bins = np.arange(int(np.floor(duration))+1, dtype=float)
        n, _ = np.histogram(frame/fs-start/fs, bins=bins)
        summary['one_second_count_quantiles'] = np.quantile(n,[0,.05,.25,.5,.75,.95,1]).tolist()
        summary['one_second_empty_fraction'] = float((n==0).mean())
    return summary, unique_codes


def sampled_overlap(a,b):
    ia=np.linspace(0,len(a)-1,min(4096,len(a))).astype(int)
    aa=a[ia]
    pos=np.searchsorted(b,aa)
    return float(np.mean((pos<len(b)) & (b[np.minimum(pos,len(b)-1)]==aa)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path,default=Path(__file__).resolve().parents[1]/'raw')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'raw_audit.json')
    args=parser.parse_args()
    summaries=[]
    code_arrays=[]
    for path in sorted(args.raw.rglob('*.mat')):
        summary,codes=audit_one(path,args.raw)
        summaries.append(summary)
        code_arrays.append(codes)
        print(summary['record'],summary['nonzero_spike_events'],'events',summary['duration_seconds'],'seconds','ties',round(summary['adjacent_tied_event_fraction'],4),flush=True)
    overlaps=[]
    for i,a in enumerate(code_arrays):
        for j in range(i+1,len(code_arrays)):
            b=code_arrays[j]
            sa=sampled_overlap(a,b)
            sb=sampled_overlap(b,a)
            if max(sa,sb)<.1:
                continue
            n=int(np.intersect1d(a,b,assume_unique=True).size)
            overlaps.append({'record_a':summaries[i]['record'],'record_b':summaries[j]['record'],'identical_frame_and_channel_events':n,'fraction_of_a':n/len(a),'fraction_of_b':n/len(b),'a_is_subset_of_b':n==len(a),'b_is_subset_of_a':n==len(b)})
    report={
        'source':'doi:10.5061/dryad.5k67r; uploaded complete ZIP',
        'records':summaries,
        'total_nonzero_events':sum(r['nonzero_spike_events'] for r in summaries),
        'substantial_frame_channel_overlaps':overlaps,
        'notes':[
            'BIC d1 has no sampling frequency or declared start/stop metadata; do not infer physical seconds by filename similarity.',
            'Same-frame events have unresolved within-frame order; arbitrary channel ordering must not be used as observed physical ordering.',
            'Different MAT files with shared events must not be treated as independent experimental replicates.',
            'Sparse shapes of SPONT d9-d14 may truncate trailing zero entries; declared StopFrame defines the observation end.',
            'Electrode labels are observation channels, not verified isolated neurons.',
            'SPONT d9-d14 encode nonbinary positive spike values; count nonzero locations as events and do not sum stored values as spike multiplicities.',
            'All overlap fractions count exact matches of original frame index and physical electrode coordinate; no time shifting performed.'
        ]
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print('TOTAL',report['total_nonzero_events'])
    print('OVERLAPS',json.dumps(overlaps,indent=2))


if __name__=='__main__':
    main()
