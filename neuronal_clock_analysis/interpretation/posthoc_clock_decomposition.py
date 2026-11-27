#!/usr/bin/env python3
"""Reproduce the posthoc audits of the already fitted, UNFILTERED clocks.

Run from any directory:
    python interpretation/posthoc_clock_decomposition.py

Inputs are the saved main/survey predictions, models and feature caches, raw
records, and interpretation/channel_audit_all_electrodes.csv. No model is fit,
no penalty is selected, and no existing coefficients are changed. Outputs go to
audit/posthoc_*.json and audit/posthoc_recurrence_channels.csv.

The fixed-coefficient removals describe the existing fitted clock; they are not
refitted feature ablations. Covariance allocations are an additive description
of these predictions, not a causal attribution to neurons or detection hardware.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import clock_analysis as ca

PRIMARY = ['d2_basal_main', 'd2_BIC_main']
REVIEW_LABELS = PRIMARY+['screen_spont_d9_spont', 'screen_spont_d6_spont', 'screen_bic_d3_BIC']


def saved_order_data(label):
    cfg = json.loads((ROOT/'results'/label/'config.json').read_text())
    raw = Path(cfg['record'])
    prefix = ROOT/'cache'/(raw.parent.name+'_'+raw.stem+
        f'_tie{cfg["tie_seed"]}_g{cfg["guard_seconds"]:g}_cap{cfg["cap_per_block_per_duration"]}'
        f'_d{cfg["delta"]:g}_shuffle0')
    order = np.load(str(prefix)+'_order.npy', mmap_mode='r')
    pred = pd.read_csv(ROOT/'results'/label/'predictions.csv.gz')
    ps = pred[pred.model == 'Sigma'].copy()
    ps['_sample'] = ps.pair_id.str.rsplit('_', n=1).str[-1].astype(int)
    ps = ps.sort_values(['block', 'duration_index', '_sample', 'branch']).reset_index(drop=True)
    assert len(ps) == len(order)
    window_hash = hashlib.sha256(ps[['start_frame', 'end_frame']]
                                .to_numpy(dtype='<i8').tobytes()).hexdigest()
    metadata_path = Path(str(prefix)+'.json')
    if not metadata_path.exists():
        metadata_path = prefix.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text())
    assert window_hash == metadata['window_hash'], label
    ps['_cache_row'] = np.arange(len(ps))
    return cfg, pred, ps, order


def order_weights(label, fold):
    with np.load(ROOT/'models'/label/f'fold{fold}_Sigma.npz', allow_pickle=False) as model:
        return model['coef'][-512:].copy()


def order_family_audit():
    output = []
    family_names = ['adjacent_symmetric', 'adjacent_antisymmetric', 'lag_symmetric',
                    'lag_antisymmetric', 'repeat', 'displacement', 'quarters', 'halves']
    for label in REVIEW_LABELS:
        _, pred, ps, order = saved_order_data(label)
        ps = ps[ps.nominal_tau >= .4].copy().reset_index(drop=True)
        pn = pred[pred.model == 'N'].set_index(['pair_id', 'branch'])
        ps['N'] = pn.loc[pd.MultiIndex.from_frame(ps[['pair_id', 'branch']]), 'prediction'].to_numpy()
        families = np.zeros((len(ps), 8))
        for fold in range(5):
            select = ps.fold.to_numpy() == fold
            rows = ps.loc[select, '_cache_row'].to_numpy()
            weights = order_weights(label, fold)
            coefficients = np.zeros((512, 8))
            W = weights[:256].reshape(16, 16)
            coefficients[:256, 0] = ((W+W.T)/2).ravel()
            coefficients[:256, 1] = ((W-W.T)/2).ravel()
            for start in [256, 272, 288]:
                W = weights[start:start+16].reshape(4, 4)
                coefficients[start:start+16, 2] = ((W+W.T)/2).ravel()
                coefficients[start:start+16, 3] = ((W-W.T)/2).ravel()
            coefficients[304:320:2, 4] = weights[304:320:2]
            coefficients[305:320:2, 5] = weights[305:320:2]
            coefficients[320:384, 6] = weights[320:384]
            coefficients[384:512, 7] = weights[384:512]
            assert np.allclose(coefficients.sum(1), weights)
            families[select] = np.asarray(order[rows], dtype=float)@coefficients
        for k, name in enumerate(family_names):
            ps[name] = families[:, k]
        ps['O'] = families.sum(1)
        ps['C'] = ps.prediction-ps.O
        ps['count_reweighting'] = ps.C-ps.N
        ps['D'] = ps.prediction-ps.N
        for _, group in ps.groupby('nominal_tau'):
            center = group[group.branch == 0]
            low, high = group[group.branch == -1], group[group.branch == 1]
            tau = float(center.tau.iloc[0])
            span = float(high.tau.iloc[0]-low.tau.iloc[0])
            slope = lambda key: float((high[key].mean()-low[key].mean())/span)
            variance = lambda key: float(center[key].var(ddof=1))
            covariance = lambda a, b: float(center[[a, b]].cov().iloc[0, 1])
            varN, varS = variance('N'), variance('prediction')
            gain = varN-varS
            row = {'run':label, 'tau':tau, 'n':len(center), 'variance_N':varN,
                   'variance_Sigma':varS, 'variance_joint_count_component':variance('C'),
                   'variance_order_component':variance('O'),
                   'covariance_count_order':covariance('C', 'O'),
                   'correlation_count_order':float(center[['C', 'O']].corr().iloc[0, 1]),
                   'slope_count_component':slope('C'), 'slope_order_component':slope('O'),
                   'J_N':tau*tau*slope('N')**2/varN,
                   'J_Sigma':tau*tau*slope('prediction')**2/varS,
                   'J_joint_count_component':tau*tau*slope('C')**2/variance('C'), 'family':{}}
            # With D = Sigma-N = sum_k D_k, these allocations sum exactly to
            # Var[N]-Var[Sigma]: a_k = -2 Cov[N,D_k]-Cov[D,D_k].
            for name in ['count_reweighting']+family_names:
                attribution = -2*covariance('N', name)-covariance('D', name)
                without = center.prediction-center[name]
                without_slope = slope('prediction')-slope(name)
                row['family'][name] = {
                    'variance_gain_attribution':attribution,
                    'fraction_of_total_variance_gain':attribution/gain if gain else None,
                    'std_contribution_seconds':float(center[name].std(ddof=1)),
                    'response_contribution':slope(name),
                    'J_without_fixed_coefficient_family':tau*tau*without_slope**2/float(without.var(ddof=1))}
            assert abs(sum(x['variance_gain_attribution'] for x in row['family'].values())-gain) < 1e-8
            output.append(row)
        print('ORDER_FAMILIES', label, flush=True)
    (ROOT/'audit'/'posthoc_order_contributions.json').write_text(json.dumps(output, indent=2))


def recurrence_lag_audit():
    output = []
    for label in PRIMARY:
        _, _, pred, order = saved_order_data(label)
        pred = pred[pred.nominal_tau == 1.6].copy().reset_index(drop=True)
        recurrence = np.zeros((len(pred), 8))
        weights = []
        for fold in range(5):
            select = pred.fold.to_numpy() == fold
            w = order_weights(label, fold)[304:320:2]
            weights.append(w)
            recurrence[select] = order[pred.loc[select, '_cache_row'].to_numpy()][:, 304:320:2]*w
        for k, lag in enumerate(ca.LAGS):
            pred['r'+str(lag)] = recurrence[:, k]
        center = pred[pred.branch == 0]
        low, high = pred[pred.branch == -1], pred[pred.branch == 1]
        tau, span = center.tau.iloc[0], high.tau.iloc[0]-low.tau.iloc[0]
        for k, lag in enumerate(ca.LAGS):
            key = 'r'+str(lag)
            response = (high[key].mean()-low[key].mean())/span
            full_response = (high.prediction.mean()-low.prediction.mean())/span
            output.append({'run':label, 'lag':lag,
                'coefficients_by_fold':[float(w[k]) for w in weights],
                'response_contribution':response, 'std_contribution':center[key].std(ddof=1),
                'J_without_fixed_lag':tau*tau*(full_response-response)**2/
                                     (center.prediction-center[key]).var(ddof=1)})
        print('RECURRENCE_LAGS', label, flush=True)
    (ROOT/'audit'/'posthoc_recurrence_lags.json').write_text(json.dumps(output, indent=2))


def recurrence_channel_audit():
    channel_audit = pd.read_csv(ROOT/'interpretation'/'channel_audit_all_electrodes.csv')
    all_channels, output = [], []
    for label in PRIMARY:
        cfg = json.loads((ROOT/'results'/label/'config.json').read_text())
        record = ca.load_record(ROOT/'raw'/cfg['record'], tie_seed=cfg['tie_seed'])
        pred = pd.read_csv(ROOT/'results'/label/'predictions.csv.gz')
        pred = pred[(pred.model == 'Sigma') & (pred.nominal_tau == 1.6)].copy().reset_index(drop=True)
        weights = [order_weights(label, fold)[304:320:2] for fold in range(5)]
        G = np.zeros((len(pred), 4096))
        delays = [[] for _ in ca.LAGS]
        actual_pairs = np.zeros((8, 4096), dtype=np.int64)
        starts = np.searchsorted(record.frame, pred.start_frame.to_numpy(), side='left')
        ends = np.searchsorted(record.frame, pred.end_frame.to_numpy(), side='left')
        for k, (start, end) in enumerate(zip(starts, ends)):
            labels, frames = record.channel[start:end], record.frame[start:end]
            n = len(labels)
            w = weights[int(pred.fold.iloc[k])]
            counts = np.bincount(labels, minlength=4096).astype(float)
            expected_scalar = 0
            for li, lag in enumerate(ca.LAGS):
                if n <= lag:
                    continue
                same = labels[:-lag] == labels[lag:]
                histogram = np.bincount(labels[:-lag][same], minlength=4096)
                G[k] += w[li]*histogram
                expected_scalar += w[li]*(n-lag)/(n*(n-1))
                if pred.branch.iloc[k] == 0:
                    delays[li].append((frames[lag:]-frames[:-lag])[same])
                    actual_pairs[li] += histogram
            G[k] -= expected_scalar*counts*(counts-1)
        center = pred.branch.to_numpy() == 0
        low, high = pred.branch.to_numpy() == -1, pred.branch.to_numpy() == 1
        span = float(pred.loc[high, 'tau'].iloc[0]-pred.loc[low, 'tau'].iloc[0])
        gc = G[center]
        total = gc.sum(1)
        centered = gc-gc.mean(0)
        covariance = (centered.T@(total-total.mean()))/(len(total)-1)
        variance = total.var(ddof=1)
        channels = pd.DataFrame({
            'record':record.name,
            'channel':[f'Ch{i//64+1:02d}_{i%64+1:02d}' for i in range(4096)],
            'recurrence_score_std':gc.std(0, ddof=1),
            'recurrence_variance_contribution':covariance,
            'recurrence_variance_share':covariance/variance,
            'recurrence_response_contribution':(G[high].mean(0)-G[low].mean(0))/span,
            'same_channel_pairs_all_lags':actual_pairs.sum(0)})
        channels = channels.merge(channel_audit, on=['record', 'channel'], how='left')
        channels = channels.sort_values('recurrence_variance_contribution', ascending=False)
        all_channels.append(channels)
        row = {'run':label, 'recurrence_variance':float(variance),
               'recurrence_response':float((G[high].sum(1).mean()-G[low].sum(1).mean())/span),
               'top5_variance_share':float(channels.head(5).recurrence_variance_share.sum()),
               'top10_variance_share':float(channels.head(10).recurrence_variance_share.sum()),
               'top20_variance_share':float(channels.head(20).recurrence_variance_share.sum()),
               'lag_delay_stats':[]}
        for lag, values in zip(ca.LAGS, delays):
            dt = np.concatenate(values)/record.fs*1000
            statistics = {'lag':lag, 'n_same_channel_pairs':len(dt),
                          'median_ms':float(np.median(dt)), 'q10_ms':float(np.quantile(dt, .1)),
                          'q90_ms':float(np.quantile(dt, .9))}
            statistics.update({f'fraction_lt_{threshold}ms':float(np.mean(dt < threshold))
                               for threshold in [1, 2, 3, 5, 10, 20]})
            row['lag_delay_stats'].append(statistics)
        output.append(row)
        print('RECURRENCE_CHANNELS', label, flush=True)
    (ROOT/'audit'/'posthoc_recurrence_channels.json').write_text(json.dumps(output, indent=2))
    pd.concat(all_channels, ignore_index=True).to_csv(ROOT/'audit'/'posthoc_recurrence_channels.csv', index=False)


def recurrence_rate_group_audit():
    data = pd.read_csv(ROOT/'audit'/'posthoc_recurrence_channels.csv')
    output = []
    for record, group in data.groupby('record'):
        total_response = group.recurrence_response_contribution.sum()
        total_count = group['count'].sum()
        total_pairs = group.same_channel_pairs_all_lags.sum()
        for name, select in [('above_15Hz', group.rate_per_s > 15),
                             ('published_band', group.rate_per_s.between(.1, 15)),
                             ('below_point1Hz', group.rate_per_s < .1)]:
            subset = group[select]
            output.append({'record':record, 'group':name, 'n_channels':len(subset),
                'raw_event_fraction':subset['count'].sum()/total_count,
                'same_channel_pair_fraction':subset.same_channel_pairs_all_lags.sum()/total_pairs,
                'recurrence_variance_covariance_share':subset.recurrence_variance_share.sum(),
                'recurrence_response':subset.recurrence_response_contribution.sum(),
                'recurrence_response_fraction':subset.recurrence_response_contribution.sum()/total_response})
    (ROOT/'audit'/'posthoc_recurrence_rate_groups.json').write_text(json.dumps(output, indent=2))


def main():
    (ROOT/'audit').mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        order_family_audit()
        recurrence_lag_audit()
        recurrence_channel_audit()
        recurrence_rate_group_audit()


if __name__ == '__main__':
    main()
