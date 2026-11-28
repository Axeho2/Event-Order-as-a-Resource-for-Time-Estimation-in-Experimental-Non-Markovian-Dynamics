#!/usr/bin/env python3
"""Fit deployable clocks on all calibration blocks after cross-validation.

These full-data model files are for subsequent use. Reported performance always
comes from the separately saved out-of-fold predictions, never their fitting data.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from clock_analysis import (ROOT,load_record,construct_windows,build_features,
                            CalibratedClock,COUNT_NAMES,ORDER_NAMES,DURATIONS)


def fit_final(label):
    directory=ROOT/'results'/label
    config=json.loads((directory/'config.json').read_text())
    selection=pd.DataFrame(json.loads((directory/'selection.json').read_text()))
    record=load_record(ROOT/'raw'/config['record'],tie_seed=config['tie_seed'])
    windows=construct_windows(record,guard_s=config['guard_seconds'],cap=config['cap_per_block_per_duration'],delta=config['delta'])
    tag=f"tie{config['tie_seed']}_g{config['guard_seconds']:g}_cap{config['cap_per_block_per_duration']}_d{config['delta']:g}_shuffle0"
    counts,extra,order=build_features(record,windows,ROOT/'cache',shuffle=False,tag=tag)
    center=windows.branch.to_numpy()==0
    base=sparse.hstack((counts,sparse.csr_matrix(extra)),format='csr',dtype=float)
    names=[f'count_{i//64+1:02d}_{i%64+1:02d}' for i in range(4096)]+COUNT_NAMES
    finaldir=ROOT/'models'/label/'full_data';finaldir.mkdir(parents=True,exist_ok=True)
    result=[]
    for model in ('N','Sigma'):
        risks=selection[selection.model==model].groupby('ridge').validation_mse.mean()
        ridge=float(risks.idxmin())
        X=base if model=='N' else sparse.hstack((base,sparse.csr_matrix(order)),format='csr')
        clock=CalibratedClock(ridge).fit(X[center],windows.loc[center,'duration_index'].to_numpy(),windows.loc[center,'tau'].to_numpy())
        features=names if model=='N' else names+ORDER_NAMES
        clock.save(finaldir/f'{model}.npz',features,
                   {'record':record.name,'model':model,'log_counts':False,'features_version':1,
                    'tie_seed':config['tie_seed'],'nominal_durations':DURATIONS.tolist(),
                    'fit_scope':'all five calibration blocks; performance assessed separately by outer-fold predictions',
                    'ridge_selection':'minimum mean inner-validation absolute MSE across folds'})
        result.append({'model':model,'ridge':ridge,'mean_validation_risks':{str(k):float(v) for k,v in risks.items()},
                       'diagnostics':clock.diagnostics})
        print(label,model,'final ridge',ridge,flush=True)
    (finaldir/'fit_details.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',nargs='+',default=['d2_basal_main','d2_BIC_main'])
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        for label in args.labels:
            fit_final(label)
