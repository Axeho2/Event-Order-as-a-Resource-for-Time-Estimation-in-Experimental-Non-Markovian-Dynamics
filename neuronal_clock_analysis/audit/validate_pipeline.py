#!/usr/bin/env python3
"""Independent small checks for the fixed-window calibrated-clock pipeline.

This script does not rerun the experimental fits and does not modify source.
It writes only pipeline_validation.json beside itself.
"""
from pathlib import Path
import importlib.util
import hashlib
import inspect
import json
import sys

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
spec = importlib.util.spec_from_file_location('validated_clock_analysis', ROOT/'src'/'clock_analysis.py')
clock = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = clock
spec.loader.exec_module(clock)


def feature_checks():
    rng = np.random.default_rng(813)
    max_difference = 0.
    trials = 0
    for length in (0, 1, 2, 17, 400):
        labels = rng.integers(0, 4096, size=length, dtype=np.int32)
        idx, vals, count, order = clock.label_features(labels)
        assert count.size == len(clock.COUNT_NAMES)
        assert order.size == len(clock.ORDER_NAMES)
        assert np.isfinite(count).all() and np.isfinite(order).all()
        assert vals.sum() == length
        for _ in range(10):
            ii, vv, cc, oo = clock.label_features(rng.permutation(labels))
            assert np.array_equal(ii, idx) and np.array_equal(vv, vals)
            difference = float(np.max(np.abs(cc-count)))
            max_difference = max(max_difference, difference)
            assert difference == 0
            assert np.isfinite(oo).all()
            trials += 1
    signature = str(inspect.signature(clock.label_features))
    assert tuple(inspect.signature(clock.label_features).parameters) == ('labels',)
    return {'passed': True, 'tested_lengths': [0,1,2,17,400],
            'permutation_trials': trials,
            'max_count_feature_permutation_difference': max_difference,
            'empty_and_single_event_features_finite': True,
            'public_feature_function_signature': signature,
            'count_extra_dimension': len(clock.COUNT_NAMES),
            'order_extra_dimension': len(clock.ORDER_NAMES)}


def window_checks():
    record = clock.Record('synthetic_900s', np.empty(0,dtype=np.int64),
                          np.empty(0,dtype=np.int32), 7022., 0, 6319800, 1)
    windows = clock.construct_windows(record,guard_s=9.,cap=1200,delta=.2)
    alternate = clock.construct_windows(record,guard_s=9.,cap=1200,delta=.1)
    center = windows[windows.branch==0].sort_values('pair_id')
    center_alt = alternate[alternate.branch==0].sort_values('pair_id')
    assert np.array_equal(center.pair_id.to_numpy(),center_alt.pair_id.to_numpy())
    assert np.array_equal(center.start_frame.to_numpy(),center_alt.start_frame.to_numpy())
    assert np.array_equal(center.end_frame.to_numpy(),center_alt.end_frame.to_numpy())
    assert windows.block.nunique()==5
    guard=int(round(9*record.fs))
    edges=np.linspace(record.start,record.stop,6).astype(np.int64)
    minimum_gap=np.inf
    for (block,j), group in windows.groupby(['block','duration_index']):
        lo,hi=edges[block]+guard,edges[block+1]-guard
        assert np.all(group.start_frame>=lo)
        assert np.all(group.end_frame<=hi)
        plus=group[group.branch==1].sort_values('start_frame')
        gaps=plus.start_frame.to_numpy()[1:]-plus.end_frame.to_numpy()[:-1]
        assert np.all(gaps>=0)
        if len(gaps): minimum_gap=min(minimum_gap,int(gaps.min()))
        for pair_id,pair in group.groupby('pair_id'):
            assert set(pair.branch)=={-1,0,1}
            assert pair.start_frame.nunique()==1
            assert pair.sort_values('branch').end_frame.is_monotonic_increasing
        # Both perturbation settings reserve the same largest support.
        center_length=int(round(clock.DURATIONS[j]*record.fs))
        support=int(round(center_length*1.2))
        for settings in (windows,alternate):
            g=settings[(settings.block==block)&(settings.duration_index==j)&(settings.branch==0)]
            starts=np.sort(g.start_frame.to_numpy())
            assert np.all(starts+support<=hi)
            assert np.all(starts[1:]>=starts[:-1]+support)
    filled=clock.Record(record.name,np.array([0,15,111,500000]),
                        np.array([2,4,7,10]),record.fs,record.start,record.stop,1)
    filled_windows=clock.construct_windows(filled,guard_s=9.,cap=1200,delta=.2)
    assert windows.equals(filled_windows)
    source=inspect.getsource(clock.construct_windows)
    assert 'searchsorted' not in source and 'record.channel' not in source and 'record.frame' not in source
    return {'passed': True,'n_rows_including_three_horizons':len(windows),
            'n_center_windows':len(center),'n_temporal_blocks':5,'guard_seconds_each_end':9.,
            'windows_within_guarded_blocks':True,
            'largest_support_disjoint_within_duration_and_block':True,
            'minimum_gap_frames_between_largest_windows':int(minimum_gap),
            'same_start_for_minus_center_plus':True,
            'delta_01_02_center_windows_identical':True,
            'window_metadata_identical_for_silent_and_nonempty_records':True,
            'sampling_uses_wall_time_strata_not_event_starts':True,
            'different_duration_groups_may_overlap':True}


def solver_checks():
    rng=np.random.default_rng(12317)
    taus=np.array([.08,.2,.55,1.2])
    sizes=[61,87,73,99]
    p=13
    shifts=rng.normal(size=(len(taus),p))
    transform=rng.normal(size=(p,p))
    transform=transform@transform.T/p+np.eye(p)
    rescaling=np.logspace(-2,2,p)
    xs=[];groups=[];targets=[]
    for j,(tau,n) in enumerate(zip(taus,sizes)):
        x=(rng.normal(size=(n,p))@transform*(.2+.1*j)+shifts[j])*rescaling
        xs.append(x);groups.extend([j]*n);targets.extend([tau]*n)
    X=np.vstack(xs);groups=np.asarray(groups);targets=np.asarray(targets)
    means=np.array([X[groups==j].mean(0) for j in range(len(taus))])
    covs=np.array([np.cov(X[groups==j],rowvar=False,ddof=0) for j in range(len(taus))])
    C=covs.mean(0)
    diag=np.diag(C)
    M=np.column_stack((np.ones(len(taus)),means))
    details=[]
    prepared=clock.PreparedClockProblem(sparse.csr_matrix(X),groups,targets)
    for ridge in (.003,.3,30.):
        model=clock.CalibratedClock(ridge).fit(sparse.csr_matrix(X),groups,targets)
        H=np.zeros((p+1,p+1));H[1:,1:]=C+ridge*np.diag(diag)
        KKT=np.block([[H,M.T],[M,np.zeros((len(taus),len(taus)))]])
        rhs=np.r_[np.zeros(p+1),taus]
        dense=np.linalg.solve(KKT,rhs)[:p+1]
        iterative=np.r_[model.intercept,model.coef]
        fitted=model.predict(X)
        dense_pred=np.column_stack((np.ones(len(X)),X))@dense
        prediction_difference=float(np.max(np.abs(fitted-dense_pred)))
        constraint_difference=float(np.max(np.abs(M@iterative-taus)))
        dense_objective=float(dense@H@dense)
        iterative_objective=float(iterative@H@iterative)
        relative_objective_difference=abs(iterative_objective/dense_objective-1)
        assert prediction_difference<2e-5
        assert constraint_difference<1e-6
        assert relative_objective_difference<2e-6
        coef_prepared,intercept_prepared,diag_prepared=prepared.solve(ridge)
        prepared_vector=np.r_[intercept_prepared,coef_prepared]
        prepared_prediction=np.column_stack((np.ones(len(X)),X))@prepared_vector
        prepared_difference=float(np.max(np.abs(prepared_prediction-dense_pred)))
        prepared_objective=float(prepared_vector@H@prepared_vector)
        assert prepared_difference<2e-5
        assert abs(prepared_objective/dense_objective-1)<2e-6
        assert diag_prepared['constraint_max_abs_error']<1e-6
        details.append({'ridge':ridge,'max_prediction_difference':prediction_difference,
                        'max_absolute_calibration_error':constraint_difference,
                        'dense_objective':dense_objective,'pipeline_objective':iterative_objective,
                        'relative_objective_difference':relative_objective_difference,
                        'prepared_prediction_difference':prepared_difference,
                        'prepared_objective':prepared_objective,
                        'prepared_constraint_error':diag_prepared['constraint_max_abs_error']})
    return {'passed':True,'independent_dense_full_intercept_KKT':True,
            'unequal_group_sizes':sizes,'feature_rescaling_range':[.01,100.],
            'original_scale_objective':'a^T mean(Cov_j) a + ridge * a^T diag(mean(Cov_j)) a; intercept unpenalized',
            'results':details}


def poisson_checks():
    rng=np.random.default_rng(9321)
    rate=37.
    repetitions=200000
    delta=.2
    details=[]
    for tau in clock.DURATIONS:
        minus=rng.poisson(rate*tau*(1-delta),size=repetitions)
        center=minus+rng.poisson(rate*tau*delta,size=repetitions)
        plus=center+rng.poisson(rate*tau*delta,size=repetitions)
        zminus=minus/rate;z=center/rate;zplus=plus/rate
        slope=float((zplus-zminus).mean()/(2*delta*tau))
        variance=float(z.var(ddof=1))
        J=tau*tau*slope*slope/variance
        theory=rate*tau
        scale=.7;offset=.123
        z_rescaled=scale*z+offset
        slope_rescaled=((scale*zplus+offset)-(scale*zminus+offset)).mean()/(2*delta*tau)
        J_rescaled=tau*tau*slope_rescaled*slope_rescaled/z_rescaled.var(ddof=1)
        assert abs(J/theory-1)<.025
        assert abs(slope-1)<.015
        assert abs(J_rescaled/J-1)<1e-12
        details.append({'tau':float(tau),'empirical_mean':float(z.mean()),'theoretical_mean':float(tau),
                        'empirical_variance':variance,'theoretical_variance':float(tau/rate),
                        'empirical_response_slope':slope,'empirical_J':float(J),
                        'theoretical_log_time_Fisher_information':float(theory),
                        'J_relative_error':float(J/theory-1),
                        'J_under_affine_readout':float(J_rescaled)})
    return {'passed':True,'known_rate_per_second':rate,'independent_replicates_per_duration':repetitions,
            'predictor':'N / known_calibrated_rate','unknown_time_not_predictor_input':True,
            'common_start_nested_poisson_counts':True,'delta':delta,
            'response_correction_affine_invariance_verified':True,'results':details}


def main():
    with threadpool_limits(limits=1):
        report={'feature_checks':feature_checks(),'window_checks':window_checks(),
                'solver_checks':solver_checks(),'poisson_checks':poisson_checks()}
    report['all_passed']=all(x['passed'] for x in report.values())
    report['scope']='Independent mathematical and sampling checks; no experimental model fitting repeated.'
    report['source_sha256']=hashlib.sha256((ROOT/'src'/'clock_analysis.py').read_bytes()).hexdigest()
    report['numpy_version']=np.__version__
    (Path(__file__).resolve().parent/'pipeline_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
