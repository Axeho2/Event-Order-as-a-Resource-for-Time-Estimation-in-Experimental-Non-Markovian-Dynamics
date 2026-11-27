#!/usr/bin/env python3
"""Fixed-duration calibrated clocks from the original Dryad neural recordings.

The public predictor reads electrode labels only. Physical timestamps are used
only to construct labelled windows, temporal splits, and performance estimates.
No first-passage-time target and no neural network / tree model is used.

Dependencies: numpy, scipy, pandas, matplotlib, threadpoolctl.
See the accompanying README and configuration/results for the performed runs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import gc
import json
import os
from pathlib import Path
import re
import time
import warnings
import fcntl

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.linalg import LinearOperator, cg
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from prepared_solver import PreparedClockProblem

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = np.array([.05, .1, .2, .4, .8, 1.6])
RIDGES = np.array([.003, .03, .3, 3., 30., 300., 3000.])
LAGS = (1, 2, 4, 8, 16, 32, 64, 128)
CHANNEL_RE = re.compile(r"^Ch(\d+)_(\d+)$")
CHANNELS = np.arange(4096)
ROWS = CHANNELS // 64
COLS = CHANNELS % 64
GRID16 = (ROWS // 16) * 4 + COLS // 16
GRID4 = (ROWS // 32) * 2 + COLS // 32
GRID64 = (ROWS // 8) * 8 + COLS // 8
HASH64 = (CHANNELS * 37 + CHANNELS // 17) % 64
_projection_rng = np.random.default_rng(18273)
COUNT_PROJECTION = _projection_rng.choice([-1., 1.], size=(24, 4096))


@contextmanager
def analysis_lock(label):
    """Serialize duplicate launches of the same result label (Unix/macOS)."""
    directory=ROOT/'results'/label
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'analysis.lock').open('a') as handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def stable_seed(text: str, seed: int = 0) -> int:
    return (int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) + seed) % (2**32)


@dataclass
class Record:
    name: str
    frame: np.ndarray
    channel: np.ndarray
    fs: float
    start: int
    stop: int
    tie_seed: int


def load_record(path: Path, tie_seed: int = 20261126) -> Record:
    d = loadmat(path, squeeze_me=True, struct_as_record=False)
    if not all(k in d for k in ('SamplingFrequency', 'StartFrame', 'StopFrame')):
        raise ValueError(f"Physical-time metadata missing: {path}")
    frames, channels = [], []
    for key, value in d.items():
        m = CHANNEL_RE.match(key)
        if not m:
            continue
        row, col = map(int, m.groups())
        if not (1 <= row <= 64 and 1 <= col <= 64):
            raise ValueError(f"Invalid electrode coordinate: {key}")
        if sparse.issparse(value):
            coo = value.tocoo()
            valid = coo.data != 0
            frames.append(coo.row[valid].astype(np.int64))
            channels.append(np.full(valid.sum(), (row-1)*64+col-1, dtype=np.int32))
        elif np.size(value):
            raise ValueError(f"Unexpected dense channel: {key}")
    frame = np.concatenate(frames)
    channel = np.concatenate(channels)
    # Fix an independent random order within each unresolved acquisition frame.
    # The rule is record-wide, hence consistent across nested windows.
    name = str(path.relative_to(ROOT/'raw'))
    rng = np.random.default_rng(stable_seed(name, tie_seed))
    order = np.lexsort((rng.random(len(frame)), frame))
    frame, channel = frame[order], channel[order]
    fs = float(d['SamplingFrequency'])
    start, stop = int(d['StartFrame']), int(d['StopFrame'])
    assert np.all((frame >= start) & (frame < stop))
    return Record(name, frame, channel, fs, start, stop, tie_seed)


def feature_names():
    count = ['total_count', 'sqrt_count', 'log1p_count', 'count_squared',
             'distinct', 'distinct_fraction', 'entropy', 'count_times_entropy',
             'sum_count_squared', 'collision_fraction', 'max_count', 'max_fraction',
             'sum_sqrt_counts', 'sum_log1p_counts']
    for threshold in (2, 4, 8, 16):
        count += [f'channels_ge_{threshold}', f'fraction_ge_{threshold}']
    for size in (16, 64):
        for transform in ('raw', 'sqrt', 'log1p', 'fraction', 'fraction_squared'):
            count += [f'grid{size}_{transform}_{k}' for k in range(size)]
    for transform in ('signed', 'fraction', 'fraction_squared', 'signed_times_logN'):
        count += [f'count_projection_{transform}_{k}' for k in range(24)]
    count += [f'perm_expected_adjacent_grid16_{a}_{b}' for a in range(16) for b in range(16)]
    for lag in (8, 32, 128):
        count += [f'perm_expected_lag{lag}_grid4_{a}_{b}' for a in range(4) for b in range(4)]
    for lag in LAGS:
        count += [f'perm_expected_repeat_lag{lag}', f'perm_expected_displacement_lag{lag}']
    order = [f'adjacent_grid16_excess_{a}_{b}' for a in range(16) for b in range(16)]
    for lag in (8, 32, 128):
        order += [f'lag{lag}_grid4_excess_{a}_{b}' for a in range(4) for b in range(4)]
    for lag in LAGS:
        order += [f'repeat_excess_lag{lag}', f'displacement_excess_lag{lag}']
    order += [f'quarter{q}_grid16_excess_{k}' for q in range(4) for k in range(16)]
    order += [f'half{q}_channelhash64_excess_{k}' for q in range(2) for k in range(64)]
    return count, order


COUNT_NAMES, ORDER_NAMES = feature_names()


def label_features(labels: np.ndarray):
    """Features from labels ONLY: no timestamps, horizon, or record position.

    Returned count features are invariant to any permutation of labels. They
    include the exact random-permutation expectation of the pair/lag features.
    Ordered features subtract these count-derived expectations. Thus the
    additional basis describes deviations from a uniform permutation at fixed
    counts, without asserting conditional independence in the real data.
    """
    labels = np.asarray(labels, dtype=np.int32)
    n = len(labels)
    counts = np.bincount(labels, minlength=4096).astype(np.float64)
    idx = np.flatnonzero(counts)
    vals = counts[idx]
    denom = max(n, 1)
    p = vals / denom
    entropy = float(-np.dot(p, np.log(p))) if n else 0.
    s2 = float(np.dot(vals, vals))
    nonlinear = [n, np.sqrt(n), np.log1p(n), n*n,
                 len(idx), len(idx)/denom, entropy, n*entropy,
                 s2, s2/denom**2, float(vals.max()) if n else 0.,
                 float(vals.max())/denom if n else 0.,
                 float(np.sqrt(vals).sum()), float(np.log1p(vals).sum())]
    for threshold in (2, 4, 8, 16):
        k = int((vals >= threshold).sum())
        nonlinear.extend([k, k/denom])
    c16 = np.bincount(GRID16[labels], minlength=16).astype(float)
    c64 = np.bincount(GRID64[labels], minlength=64).astype(float)
    for c in (c16, c64):
        nonlinear.extend(np.concatenate((c, np.sqrt(c), np.log1p(c), c/denom, (c/denom)**2)))
    projection = COUNT_PROJECTION[:, idx] @ vals
    nonlinear.extend(np.concatenate((projection, projection/denom,
                                     (projection/denom)**2, projection*np.log1p(n))))
    ordered = []
    seq16, seq4 = GRID16[labels], GRID4[labels]
    c4 = np.bincount(seq4, minlength=4).astype(float)
    for lag, seq, c, g in [(1, seq16, c16, 16)] + [(lag, seq4, c4, 4) for lag in (8, 32, 128)]:
        npairs = max(n-lag, 0)
        expected = ((np.outer(c,c)-np.diag(c)) * (npairs/(n*(n-1)))) if n>1 else np.zeros((g,g))
        actual = np.bincount(seq[:-lag]*g+seq[lag:], minlength=g*g).astype(float) if n>lag else np.zeros(g*g)
        nonlinear.extend(expected.ravel())
        ordered.extend(actual-expected.ravel())
    if n>1:
        repeat_prob = (s2-n)/(n*(n-1))
        sx, sy = np.dot(counts, ROWS), np.dot(counts, COLS)
        sumr2 = np.dot(counts, ROWS**2+COLS**2)
        expected_distance = (2*n*sumr2-2*(sx*sx+sy*sy))/(n*(n-1)*64**2)
    else:
        repeat_prob = expected_distance = 0.
    xs, ys = ROWS[labels], COLS[labels]
    for lag in LAGS:
        npairs = max(n-lag, 0)
        exp_repeat, exp_distance = npairs*repeat_prob, npairs*expected_distance
        nonlinear.extend([exp_repeat, exp_distance])
        if n>lag:
            actual_repeat = float(np.count_nonzero(labels[:-lag] == labels[lag:]))
            actual_distance = float(np.sum((xs[:-lag]-xs[lag:])**2+(ys[:-lag]-ys[lag:])**2))/64**2
        else:
            actual_repeat = actual_distance = 0.
        ordered.extend([actual_repeat-exp_repeat, actual_distance-exp_distance])
    # Event-index partitions: no physical-time bins are supplied to the clock.
    bounds = np.arange(5)*n//4
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        actual = np.bincount(seq16[lo:hi],minlength=16).astype(float)
        ordered.extend(actual-(hi-lo)/denom*c16)
    hashseq = HASH64[labels]
    hashcounts = np.bincount(hashseq,minlength=64)
    bounds = np.arange(3)*n//2
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        actual = np.bincount(hashseq[lo:hi],minlength=64).astype(float)
        ordered.extend(actual-(hi-lo)/denom*hashcounts)
    return idx, vals, np.asarray(nonlinear), np.asarray(ordered)


def construct_windows(record: Record, guard_s: float = 9., cap: int = 1200,
                      delta: float = .2, seed: int = 214):
    """Wall-time windows, including silent windows, with paired +/- horizons.

    Each of five contiguous temporal blocks is trimmed on BOTH ends. At a given
    nominal duration the largest (+) windows are disjoint. Duration groups may
    overlap, and are kept together when assigning temporal train/test roles.
    """
    edges = np.linspace(record.start,record.stop,6).astype(np.int64)
    guard = int(round(guard_s*record.fs))
    rows=[]
    rng=np.random.default_rng(stable_seed(record.name,seed))
    for block in range(5):
        lo,hi=edges[block]+guard,edges[block+1]-guard
        if hi<=lo:
            raise ValueError('Recording too short for requested temporal guards')
        for j,tau in enumerate(DURATIONS):
            center=int(round(tau*record.fs))
            lengths=[int(round(center*(1-delta))),center,int(round(center*(1+delta)))]
            # Fixed support ensures delta=.1 and .2 use identical center starts.
            maxlen=max(max(lengths),int(round(center*1.2)))
            number=min(cap,(hi-lo)//maxlen)
            # One randomly located window per equal-width wall-time stratum.
            # Every requested window is kept, including zero-spike records.
            boundaries=np.linspace(lo,hi,number+1).astype(np.int64)
            for sample,(left,right) in enumerate(zip(boundaries[:-1],boundaries[1:])):
                start=int(rng.integers(left,right-maxlen+1))
                pair_id=f'{block}_{j}_{sample}'
                for branch, length in zip((-1,0,1),lengths):
                    rows.append({'block':block,'duration_index':j,'nominal_tau':tau,
                                 'tau':length/record.fs,'branch':branch,'pair_id':pair_id,
                                 'start_frame':start,'end_frame':start+length,
                                 'start_seconds':start/record.fs})
    return pd.DataFrame(rows)


def build_features(record: Record, windows: pd.DataFrame, cache_dir: Path,
                   shuffle=False, tag='main'):
    cache_dir.mkdir(parents=True,exist_ok=True)
    prefix=cache_dir/(Path(record.name).parent.name+'_'+Path(record.name).stem+'_'+tag)
    window_hash=hashlib.sha256(windows[['start_frame','end_frame']].to_numpy(dtype='<i8').tobytes()).hexdigest()
    # Tags contain decimal points; Path.with_suffix would silently truncate them.
    metadata_path=Path(str(prefix)+'.json')
    legacy_metadata_path=prefix.with_suffix('.json')
    source_metadata=metadata_path if metadata_path.exists() else legacy_metadata_path
    arrays_exist=all(Path(str(prefix)+suffix).exists() for suffix in ('_counts.npz','_extra.npy','_order.npy'))
    if source_metadata.exists() and arrays_exist:
        cfg=json.loads(source_metadata.read_text())
        if cfg.get('nrows')==len(windows) and cfg.get('tie_seed')==record.tie_seed and cfg.get('feature_version')==1 and cfg.get('window_hash')==window_hash and cfg.get('shuffle')==shuffle:
            if source_metadata!=metadata_path:
                metadata_path.write_text(json.dumps(cfg))
            return sparse.load_npz(str(prefix)+'_counts.npz'),np.load(str(prefix)+'_extra.npy'),np.load(str(prefix)+'_order.npy')
    rng=np.random.default_rng(stable_seed(record.name,17293))
    shuffle_keys=rng.random(len(record.frame)) if shuffle else None
    starts=np.searchsorted(record.frame,windows.start_frame.to_numpy(),side='left')
    stops=np.searchsorted(record.frame,windows.end_frame.to_numpy(),side='left')
    ii,dd,ptr=[],[],[0]
    extra=np.empty((len(windows),len(COUNT_NAMES)),dtype=np.float32)
    order=np.empty((len(windows),len(ORDER_NAMES)),dtype=np.float32)
    began=time.monotonic()
    for row,(a,b) in enumerate(zip(starts,stops)):
        labels=record.channel[a:b]
        if shuffle:
            labels=labels[np.argsort(shuffle_keys[a:b],kind='stable')]
        ids,values,cf,of=label_features(labels)
        assert len(cf)==len(COUNT_NAMES) and len(of)==len(ORDER_NAMES)
        ii.append(ids.astype(np.int32));dd.append(values.astype(np.float32));ptr.append(ptr[-1]+len(ids))
        extra[row]=cf;order[row]=of
        if row and row%10000==0:
            print(f'FEATURES {record.name} {tag} {row}/{len(windows)} {time.monotonic()-began:.1f}s',flush=True)
    counts=sparse.csr_matrix((np.concatenate(dd),np.concatenate(ii),np.asarray(ptr,dtype=np.int64)),shape=(len(windows),4096))
    sparse.save_npz(str(prefix)+'_counts.npz',counts)
    np.save(str(prefix)+'_extra.npy',extra)
    np.save(str(prefix)+'_order.npy',order)
    metadata_path.write_text(json.dumps({'nrows':len(windows),'tie_seed':record.tie_seed,'feature_version':1,'shuffle':shuffle,'window_hash':window_hash,
                                                    'count_names':COUNT_NAMES,'order_names':ORDER_NAMES}))
    return counts,extra,order


class CalibratedClock:
    """Ridge-stabilized convex minimum-variance clock, exact mean constraints.

    Solve min a^T (mean_j Cov_j[phi] + ridge*diag_scale) a, with
    Ehat_j[a0+a.phi] = tau_j. All groups receive equal weight.
    The ridge is selected using validation MSE, never using test data.
    """
    def __init__(self,ridge=.03):
        self.ridge=float(ridge)

    def fit(self,X,groups,taus,prepared=None):
        if prepared is not None:
            self.coef,self.intercept,self.diagnostics=prepared.solve(self.ridge)
            self.active=prepared.active.copy()
            self.scale=prepared.scale.copy()
            return self
        X=sparse.csr_matrix(X,dtype=np.float64)
        groupvalues=np.unique(groups)
        means=np.vstack([np.asarray(X[groups==j].mean(axis=0)).ravel() for j in groupvalues])
        second=np.vstack([np.asarray(X[groups==j].power(2).mean(axis=0)).ravel() for j in groupvalues])
        var=np.maximum(np.mean(second-means**2,axis=0),0.)
        # Features have very different physical scales (count squared versus
        # fractions); do not threshold against the largest raw variance.
        self.active=np.flatnonzero(var>1e-16)
        self.scale=np.sqrt(var[self.active])
        Z=X[:,self.active].multiply(1/self.scale).tocsr()
        means=means[:,self.active]/self.scale
        groupn=np.array([np.sum(groups==j) for j in groupvalues])
        weights=np.empty(len(groups))
        for j,n in zip(groupvalues,groupn):
            weights[groups==j]=1/(len(groupvalues)*n)
        def matvec(v):
            return np.asarray(Z.T@(weights*(Z@v))).ravel()-means.T@(means@v)/len(groupvalues)+self.ridge*v
        H=LinearOperator((len(self.active),len(self.active)),matvec=matvec,dtype=np.float64)
        D=means[1:]-means[0]
        target=np.array([taus[groups==j][0] for j in groupvalues])
        d=target[1:]-target[0]
        solutions=[];cg_info=[];cg_residual=[]
        for rhs in D:
            a,info=cg(H,rhs,rtol=1e-6,atol=1e-10,maxiter=1800)
            residual=np.linalg.norm(matvec(a)-rhs)/max(np.linalg.norm(rhs),1e-30)
            if info < 0 or residual>5e-6:
                raise RuntimeError(f'CG did not converge: info={info}, residual={residual}')
            solutions.append(a);cg_info.append(int(info));cg_residual.append(float(residual))
        ZinvD=np.column_stack(solutions)
        S=D@ZinvD
        eig,V=eigh((S+S.T)/2)
        tol=max(eig.max()*1e-11,1e-14)
        keep=eig>tol
        # Preserve exact mean constraints despite the tiny antisymmetric error
        # introduced by separately solving the numerical CG systems.
        eta=np.linalg.solve(S,d) if keep.all() else np.linalg.pinv(S,rcond=1e-11)@d
        beta=ZinvD@eta
        self.intercept=float(target[0]-means[0]@beta)
        self.coef=np.zeros(X.shape[1])
        self.coef[self.active]=beta/self.scale
        actual=np.array([self.predict(X[groups==j]).mean() for j in groupvalues])
        self.diagnostics={'cg_relative_residual_max':max(cg_residual),'constraint_rank':int(keep.sum()),
                          'constraint_eigenvalues':eig.tolist(),'constraint_max_abs_error':float(np.max(np.abs(actual-target))),
                          'nfeatures_total':X.shape[1],'nfeatures_active':len(self.active),
                          'ridge':self.ridge,'ntrain':X.shape[0]}
        if self.diagnostics['constraint_max_abs_error']>1e-6:
            raise RuntimeError(f'Calibration constraints not met: {self.diagnostics}')
        return self

    def predict(self,X):
        return np.asarray(X@self.coef).ravel()+self.intercept

    def save(self,path,feature_names,metadata):
        np.savez_compressed(path,coef=self.coef,intercept=self.intercept,
                            feature_names=np.asarray(feature_names),
                            metadata=json.dumps(metadata|self.diagnostics))


def risk_metrics(pred,meta):
    rows=[]
    for j in sorted(meta.duration_index.unique()):
        sel=meta.duration_index.to_numpy()==j
        tau=float(meta.loc[sel,'tau'].iloc[0]);z=pred[sel]
        rows.append({'duration_index':int(j),'tau':tau,'mean':z.mean(),'var':z.var(ddof=1),
                     'mse':np.mean((z-tau)**2),'relative_bias':z.mean()/tau-1,
                     'negative_fraction':np.mean(z<0),'n':len(z)})
    return rows


def run_record(record_path: Path, label: str, folds=(0,1,2,3,4),
               tie_seed=20261126, shuffle=False, guard=9., cap=1200,
               delta=.2,ridges=RIDGES,log_counts=False):
    start_time=time.monotonic()
    record=load_record(record_path,tie_seed=tie_seed)
    windows=construct_windows(record,guard_s=guard,cap=cap,delta=delta)
    tag=f'tie{tie_seed}_g{guard:g}_cap{cap}_d{delta:g}_shuffle{int(shuffle)}'
    counts,extra,order=build_features(record,windows,ROOT/'cache',shuffle=shuffle,tag=tag)
    # Cached feature values are float32. Keep full-record storage in that dtype;
    # the training problem converts only the required rows to float64.
    Xn=sparse.hstack((counts,sparse.csr_matrix(extra)),format='csr',dtype=np.float32)
    names=[f'count_{i//64+1:02d}_{i%64+1:02d}' for i in range(4096)]+COUNT_NAMES
    if log_counts:
        logc=counts.copy();logc.data=np.log1p(logc.data)
        Xn=sparse.hstack((Xn,logc),format='csr')
        names += [f'log1p_count_{i//64+1:02d}_{i%64+1:02d}' for i in range(4096)]
        del logc
    del counts,extra
    gc.collect()
    directory=ROOT/'results'/label;directory.mkdir(parents=True,exist_ok=True)
    modeldir=ROOT/'models'/label;modeldir.mkdir(parents=True,exist_ok=True)
    allpred=[];allselect=[];alldiag=[]
    # Resume completed fold/model units; checkpoint files are written only after
    # predictions, diagnostics, and coefficients have all been obtained.
    if (directory/'predictions.csv.gz').exists() and (directory/'solver_diagnostics.json').exists():
        allpred=[pd.read_csv(directory/'predictions.csv.gz')]
        alldiag=json.loads((directory/'solver_diagnostics.json').read_text())
        allselect=json.loads((directory/'selection.json').read_text())
    completed={(int(d['fold']),d['model']) for d in alldiag}
    center=windows.branch.to_numpy()==0
    for testblock in folds:
        valblock=(testblock+1)%5
        train=center & ~windows.block.isin([testblock,valblock]).to_numpy()
        val=center & (windows.block.to_numpy()==valblock)
        test=windows.block.to_numpy()==testblock
        for model in ('N','Sigma'):
            if (testblock,model) in completed and (modeldir/f'fold{testblock}_{model}.npz').exists():
                print(f'RESUME {label} fold={testblock} {model}',flush=True)
                continue
            X=Xn if model=='N' else sparse.hstack((Xn,sparse.csr_matrix(order)),format='csr')
            featurelist=names if model=='N' else names+ORDER_NAMES
            Xt=X[train].tocsr();Xv=X[val].tocsr()
            problem=PreparedClockProblem(Xt,windows.loc[train,'duration_index'].to_numpy(),windows.loc[train,'tau'].to_numpy())
            trials=[];best=None
            for ridge in ridges:
                before=time.monotonic()
                clock=CalibratedClock(ridge).fit(Xt,windows.loc[train,'duration_index'].to_numpy(),windows.loc[train,'tau'].to_numpy(),prepared=problem)
                vpred=clock.predict(Xv)
                vm=risk_metrics(vpred,windows.loc[val].reset_index(drop=True))
                risk=float(np.mean([x['mse'] for x in vm]))
                trials.append({'record':record.name,'label':label,'fold':testblock,'model':model,'ridge':float(ridge),
                               'validation_mse':risk,'validation_metrics':vm,'fit_seconds':time.monotonic()-before})
                if best is None or risk<best[0]:best=(risk,clock,ridge)
                print(f'FIT {label} fold={testblock} {model} ridge={ridge:g} valMSE={risk:.7g} {time.monotonic()-before:.1f}s',flush=True)
            risk,clock,ridge=best
            pred=clock.predict(X[test])
            pm=windows.loc[test].copy();pm['prediction']=pred;pm['model']=model;pm['fold']=testblock
            pm['selected_ridge']=ridge;pm['record']=record.name;pm['run']=label
            allpred.append(pm)
            allselect.extend(trials)
            alldiag.append({'record':record.name,'fold':testblock,'model':model,'selected_validation_mse':risk}|clock.diagnostics)
            clock.save(modeldir/f'fold{testblock}_{model}.npz',featurelist,
                       {'record':record.name,'fold':testblock,'validation_fold':valblock,'tie_seed':tie_seed,'shuffle':shuffle,
                        'guard_seconds':guard,'nominal_durations':DURATIONS.tolist(),'log_counts':log_counts,'features_version':1})
            pd.concat(allpred,ignore_index=True).to_csv(directory/'predictions.csv.gz',index=False)
            (directory/'selection.json').write_text(json.dumps(allselect,indent=2))
            (directory/'solver_diagnostics.json').write_text(json.dumps(alldiag,indent=2))
            del problem,Xt,Xv,clock,best
            if model=='Sigma':del X
            gc.collect()
        print(f'DONE_FOLD {label} {testblock} elapsed={time.monotonic()-start_time:.1f}s',flush=True)
    config={'record':record.name,'label':label,'folds':list(folds),'tie_seed':tie_seed,'shuffle':shuffle,'guard_seconds':guard,
            'cap_per_block_per_duration':cap,'delta':delta,'ridges':np.asarray(ridges).tolist(),'log_counts':log_counts,
            'nominal_durations':DURATIONS.tolist(),'nwindows_total':len(windows),'n_count_features':Xn.shape[1],
            'n_additional_order_features':order.shape[1],'elapsed_seconds':time.monotonic()-start_time,
            'objective':'equal-duration-weight mean absolute variance plus standardized coefficient ridge; exact empirical mean calibration',
            'selection':'minimum equal-duration-weight absolute MSE on a disjoint validation temporal block',
            'versions':{'numpy':np.__version__}}
    (directory/'config.json').write_text(json.dumps(config,indent=2))
    return pd.concat(allpred,ignore_index=True)


def summarize_predictions(pred: pd.DataFrame, output_dir: Path, bootstrap=1500,seed=932):
    """Paired nonparametric temporal-block bootstrap, fixed fitted clocks.

    Individual fold scores are also retained. Pooled output includes between-fold
    mean differences and is deliberately not pooled by subtracting fold biases.
    Bootstrap resamples 30-second start-time clusters within each heldout fold.
    These are within-record uncertainty intervals, not biological-replicate CIs.
    """
    pred=pred.copy()
    pred['cluster']=pred.fold.astype(int)*10000+(pred.start_seconds//30).astype(int)
    output=[];bootrows=[]
    rng=np.random.default_rng(seed)
    for j,g in pred.groupby('duration_index'):
        points={}
        # A bootstrap unit contains matching models and all three horizon branches.
        center=g[g.branch==0]
        for model,gm in g.groupby('model'):
            gc=gm[gm.branch==0]
            minus=gm[gm.branch==-1].sort_values('pair_id')
            plus=gm[gm.branch==1].sort_values('pair_id')
            assert np.array_equal(minus.pair_id.to_numpy(),plus.pair_id.to_numpy())
            tau=float(gc.tau.iloc[0]);span=float(plus.tau.iloc[0]-minus.tau.iloc[0])
            z=gc.prediction.to_numpy();slope=(plus.prediction.mean()-minus.prediction.mean())/span
            var=float(np.var(z,ddof=1));mean=float(z.mean());J=tau**2*slope**2/var
            points[model]={'record':gc.record.iloc[0],'run':gc.run.iloc[0],'duration_index':int(j),
                'nominal_tau':float(gc.nominal_tau.iloc[0]),'tau':tau,'model':model,'n_test':len(gc),
                'mean_prediction':mean,'relative_bias':mean/tau-1,'variance':var,'sd':np.sqrt(var),
                'mse':float(np.mean((z-tau)**2)),'response_slope':float(slope),'J':float(J),
                'inverse_variance_time_information':1/var,'J_if_unit_response':tau**2/var,
                'negative_fraction':float(np.mean(z<0)),'n_folds':int(gc.fold.nunique())}
        # Sufficient statistics per paired physical-time cluster.
        clusters=np.sort(g.cluster.unique())
        fold_of=np.array([int(g.loc[g.cluster==c,'fold'].iloc[0]) for c in clusters])
        stats=np.zeros((len(clusters),2,3,3)) # cluster,model,branch,(n,sum,sum-square)
        for ci,c in enumerate(clusters):
            chunk=g[g.cluster==c]
            for mi,model in enumerate(('N','Sigma')):
                for bi,b in enumerate((-1,0,1)):
                    values=chunk.loc[(chunk.model==model)&(chunk.branch==b),'prediction'].to_numpy()
                    stats[ci,mi,bi]=[len(values),values.sum(),np.dot(values,values)]
        samples={model:[] for model in ('N','Sigma')};ratio_samples=[];variance_ratios=[]
        for _ in range(bootstrap):
            chosen=[]
            for fold in np.unique(fold_of):
                ci=np.flatnonzero(fold_of==fold)
                chosen.extend(rng.choice(ci,size=len(ci),replace=True))
            st=stats[np.asarray(chosen)].sum(axis=0)
            js=[];vs=[]
            for mi,model in enumerate(('N','Sigma')):
                n,s,ss=st[mi,1];var=(ss-s*s/n)/(n-1)
                slope=(st[mi,2,1]/st[mi,2,0]-st[mi,0,1]/st[mi,0,0])/span
                jval=tau*tau*slope*slope/var
                samples[model].append((jval,slope,var,s/n/tau-1))
                js.append(jval);vs.append(var)
            ratio_samples.append(js[1]/js[0]);variance_ratios.append(vs[0]/vs[1])
        for model in ('N','Sigma'):
            a=np.array(samples[model]);point=points[model]
            for k,name in enumerate(('J','response_slope','variance','relative_bias')):
                point[name+'_lo'],point[name+'_hi']=np.quantile(a[:,k],[.025,.975]).tolist()
            output.append(point)
        ratio=points['Sigma']['J']/points['N']['J']
        bootrows.append({'record':points['N']['record'],'run':points['N']['run'],'duration_index':int(j),
                        'nominal_tau':points['N']['nominal_tau'],'tau':tau,'J_ratio_Sigma_over_N':ratio,
                        'J_ratio_lo':float(np.quantile(ratio_samples,.025)),'J_ratio_hi':float(np.quantile(ratio_samples,.975)),
                        'variance_ratio_N_over_Sigma':points['N']['variance']/points['Sigma']['variance'],
                        'variance_ratio_lo':float(np.quantile(variance_ratios,.025)),'variance_ratio_hi':float(np.quantile(variance_ratios,.975)),
                        'MSE_ratio_N_over_Sigma':points['N']['mse']/points['Sigma']['mse'],
                        'variance_reduction_fraction':1-points['Sigma']['variance']/points['N']['variance']})
    output_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(output).to_csv(output_dir/'metrics.csv',index=False)
    pd.DataFrame(bootrows).to_csv(output_dir/'comparison.csv',index=False)
    # Independent per-fold summaries (no bootstrap needed for routine reporting).
    foldrows=[]
    for (fold,j,model),g in pred.groupby(['fold','duration_index','model']):
        c=g[g.branch==0];lo=g[g.branch==-1];hi=g[g.branch==1]
        tau=float(c.tau.iloc[0]);slope=(hi.prediction.mean()-lo.prediction.mean())/(hi.tau.iloc[0]-lo.tau.iloc[0])
        var=c.prediction.var(ddof=1)
        foldrows.append({'fold':fold,'duration_index':j,'model':model,'tau':tau,'mean':c.prediction.mean(),
                         'relative_bias':c.prediction.mean()/tau-1,'variance':var,'slope':slope,'J':tau*tau*slope*slope/var,
                         'n_test':len(c)})
    pd.DataFrame(foldrows).to_csv(output_dir/'fold_metrics.csv',index=False)
    return pd.DataFrame(output),pd.DataFrame(bootrows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',default='BIC_recordings/d2_basal.mat')
    parser.add_argument('--label',default='d2_basal_main')
    parser.add_argument('--folds',default='0,1,2,3,4')
    parser.add_argument('--tie-seed',type=int,default=20261126)
    parser.add_argument('--shuffle',action='store_true')
    parser.add_argument('--guard',type=float,default=9.)
    parser.add_argument('--cap',type=int,default=1200)
    parser.add_argument('--delta',type=float,default=.2)
    parser.add_argument('--ridges',default='.003,.03,.3,3,30,300,3000')
    parser.add_argument('--log-counts',action='store_true')
    parser.add_argument('--bootstrap',type=int,default=1500)
    parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args()
    with analysis_lock(args.label), threadpool_limits(limits=2):
        if args.summarize_only:
            pred=pd.read_csv(ROOT/'results'/args.label/'predictions.csv.gz')
        else:
            pred=run_record(ROOT/'raw'/args.record,args.label,folds=tuple(map(int,args.folds.split(','))),
                            tie_seed=args.tie_seed,shuffle=args.shuffle,guard=args.guard,cap=args.cap,delta=args.delta,
                            ridges=np.array(list(map(float,args.ridges.split(',')))),log_counts=args.log_counts)
        metrics,comparison=summarize_predictions(pred,ROOT/'results'/args.label,bootstrap=args.bootstrap)
    print(comparison.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
