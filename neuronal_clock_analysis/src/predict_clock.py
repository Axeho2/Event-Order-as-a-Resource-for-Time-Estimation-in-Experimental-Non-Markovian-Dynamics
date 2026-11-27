#!/usr/bin/env python3
"""Read elapsed time from an untimed sequence using saved calibrated weights.

Electrode labels are zero-based: label=(row-1)*64+(column-1), range0..4095.
The prediction function has NO time, horizon, timestamp, or position argument.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from clock_analysis import label_features


def predict_labels(labels, model_path):
    labels=np.asarray(labels)
    if labels.ndim!=1 or not np.all(np.isfinite(labels)) or not np.all(labels==np.floor(labels)):
        raise ValueError('Expected a one-dimensional array of integer electrode IDs')
    if np.any((labels<0)|(labels>=4096)):
        raise ValueError('Electrode labels must be between0and4095')
    labels=labels.astype(np.int32)
    saved=np.load(model_path,allow_pickle=False)
    meta=json.loads(str(saved['metadata']))
    ids,values,count_extra,order=label_features(labels)
    raw=np.bincount(labels,minlength=4096).astype(float)
    # Match the feature-cache precision used during fitting and validation.
    count_extra=count_extra.astype(np.float32).astype(float)
    order=order.astype(np.float32).astype(float)
    parts=[raw,count_extra]
    if meta.get('log_counts',False):
        parts.append(np.log1p(raw))
    names=saved['feature_names']
    if any(str(s).startswith('adjacent_grid16_excess_') for s in names):
        parts.append(order)
    feature=np.concatenate(parts)
    if len(feature)!=len(saved['coef']):
        raise ValueError('Saved model and feature implementation do not match')
    return float(saved['intercept']+feature@saved['coef'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--labels',type=Path,required=True,help='Numpy .npy file containing only an ordered electrode-ID array')
    args=parser.parse_args()
    prediction=predict_labels(np.load(args.labels,allow_pickle=False),args.model)
    print(json.dumps({'estimated_elapsed_seconds':prediction}))


if __name__=='__main__':
    main()

