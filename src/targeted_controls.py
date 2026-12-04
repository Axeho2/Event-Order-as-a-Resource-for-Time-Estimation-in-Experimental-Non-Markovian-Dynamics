#!/usr/bin/env python3
"""Order-only, count-preserving retinal sequence controls.

``build_order_features`` plugs into the per-record cohort runner. It never
densifies the complete count design matrix or recalculates its nonlinear count
features. Count preservation is checked in every window. A stratified sample
also checks exact float32 equivalence to EventFeatures.from_labels.

The centering means are recomputed from integer counts in float64: directly
subtracting their cached float32 values would differ from the original map's
float64 centering followed by float32 storage.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd

LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
GRID4_LAGS = (8, 32, 128, 512)


@njit(cache=True)
def shuffled_runs(labels, seed, sweeps=20):
    """Same symmetric, rejected-merge packet-swap chain as the pilot study."""
    n = len(labels)
    if n < 2:
        return labels.copy(), 0, 0, 0, 0
    run_labels = np.empty(n, np.int64)
    run_lengths = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        if i == 0 or labels[i] != labels[i - 1]:
            run_labels[m] = labels[i]
            run_lengths[m] = 1
            m += 1
        else:
            run_lengths[m - 1] += 1
    order = np.arange(m)
    np.random.seed(seed)
    accepted, proposed = 0, sweeps * m
    for step in range(proposed):
        i, j = np.random.randint(m), np.random.randint(m)
        if i == j:
            continue
        oi, oj = order[i], order[j]
        order[i], order[j] = oj, oi
        valid = True
        for k in (i - 1, i, j - 1, j):
            if 0 <= k < m - 1 and run_labels[order[k]] == run_labels[order[k + 1]]:
                valid = False
        if valid:
            accepted += 1
        else:
            order[i], order[j] = oi, oj
    result = np.empty_like(labels)
    offset = 0
    for i in range(m):
        packet = order[i]
        result[offset:offset + run_lengths[packet]] = run_labels[packet]
        offset += run_lengths[packet]
    return result, m, accepted, proposed, np.sum(order != np.arange(m))


def within_chunks(labels, keys, length=16):
    result = labels.copy()
    for start in range(0, len(labels), length):
        stop = min(start + length, len(labels))
        result[start:stop] = labels[start:stop][np.argsort(keys[start:stop], kind='stable')]
    return result


def packet_signature(labels):
    """Exact multiset of each unit's maximal-run lengths, without Python tuples."""
    if not len(labels):
        return np.empty(0, np.int64)
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(labels)])
    return np.sort(labels[starts].astype(np.int64) * (len(labels) + 1) + lengths)


class OrderOnlyMap:
    """The original 534 order statistics and exact centering, in original order."""
    def __init__(self, fmap):
        self.fmap = fmap
        self.k = len(fmap.order_names)
        self.permutation_start = len(fmap.count_names) - self.k
        expected_names = ['perm_expected_' + name.removesuffix('_excess') for name in fmap.order_names]
        if fmap.count_names[-self.k:] != expected_names or self.k != 534:
            raise ValueError('The control adapter requires the original Stafford 534-feature map')
        self.r1 = fmap.order_names.index('repeat_lag1_excess')
        self.r2 = fmap.order_names.index('repeat_lag2_excess')

    def expectation(self, counts):
        """Identical operations to the centering part of _count_features."""
        fmap = self.fmap
        counts = np.asarray(counts, dtype=np.float64)
        n = int(counts.sum())
        denom = max(n, 1)
        c4 = np.bincount(fmap.grid4, weights=counts, minlength=4)
        c16 = np.bincount(fmap.grid16, weights=counts, minlength=16)
        chash = np.bincount(fmap.hash64, weights=counts, minlength=64)
        expected = []
        for lag, grouped in [(1, c16)] + [(lag, c4) for lag in GRID4_LAGS]:
            pairs = max(n - lag, 0)
            if n > 1 and pairs:
                item = np.outer(grouped, grouped) - np.diag(grouped)
                item *= pairs / (float(n) * (n - 1))
            else:
                item = np.zeros((len(grouped), len(grouped)), dtype=np.float64)
            expected.append(item.ravel())
        if n > 1:
            repeat = np.dot(counts, counts - 1) / (float(n) * (n - 1))
            centre = (counts @ fmap.normalized_positions) / n
            distance2 = np.sum((fmap.normalized_positions - centre) ** 2, axis=1)
            displacement = 2 * np.dot(counts, distance2) / (n - 1)
        else:
            repeat = displacement = 0.0
        pairs = np.maximum(n - np.asarray(LAGS), 0)
        expected.append(np.column_stack((pairs * repeat, pairs * displacement)).ravel())
        quarters = np.diff(np.arange(5, dtype=np.int64) * n // 4)
        halves = np.diff(np.arange(3, dtype=np.int64) * n // 2)
        expected.append((quarters[:, None] / denom * c16[None, :]).ravel())
        expected.append((halves[:, None] / denom * chash[None, :]).ravel())
        return np.concatenate(expected)

    def actual(self, labels):
        fmap = self.fmap
        n = len(labels)
        seq16, seq4 = fmap.grid16[labels], fmap.grid4[labels]
        actual = []
        for lag, sequence, size in [(1, seq16, 16)] + [(lag, seq4, 4) for lag in GRID4_LAGS]:
            if n > lag:
                actual.append(np.bincount(sequence[:-lag] * size + sequence[lag:],
                                          minlength=size * size).astype(np.float64))
            else:
                actual.append(np.zeros(size * size, dtype=np.float64))
        positions = fmap.normalized_positions[labels]
        recurrence_distance = np.zeros((len(LAGS), 2), dtype=np.float64)
        for row, lag in enumerate(LAGS):
            if n > lag:
                recurrence_distance[row, 0] = np.count_nonzero(labels[:-lag] == labels[lag:])
                recurrence_distance[row, 1] = np.sum((positions[:-lag] - positions[lag:]) ** 2)
        actual.append(recurrence_distance.ravel())
        bounds = np.arange(5, dtype=np.int64) * n // 4
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            actual.append(np.bincount(seq16[lo:hi], minlength=16).astype(np.float64))
        hashseq = fmap.hash64[labels]
        bounds = np.arange(3, dtype=np.int64) * n // 2
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            actual.append(np.bincount(hashseq[lo:hi], minlength=64).astype(np.float64))
        return np.concatenate(actual)


def build_order_features(ca, record, windows, fmap, xn, original_order,
                         transform, output, seed=20261204):
    """Return full ordered features after a specified label-only transformation.

    Parameters use the same objects as the cohort runner. ``output`` is the
    project root. The caller must refit Sigma and reselect rho on these features
    while reusing ``xn`` and the original count predictions unchanged.
    """
    if transform not in {'run_packets', 'within16'}:
        raise ValueError(transform)
    began = time.monotonic()
    mapper = OrderOnlyMap(fmap)
    directory = Path(output) / 'controls_features' / transform / record['id']
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'ordered.npy'
    config_path = directory / 'transformation.json'
    window_signature = hashlib.sha256(windows[['event_start', 'event_stop']].to_numpy(np.int64).tobytes()).hexdigest()
    signature = {'record_id': record['id'], 'transform': transform, 'seed': int(seed),
                 'n_windows': len(windows), 'n_order_features': mapper.k,
                 'feature_hash': fmap.to_metadata()['feature_hash'],
                 'window_signature': window_signature}
    if path.exists() and config_path.exists():
        saved = json.loads(config_path.read_text())
        if all(saved.get(key) == value for key, value in signature.items()):
            return np.load(path, mmap_mode='r')
        raise ValueError(f'Cached control settings differ in {directory}')
    building = directory / 'ordered.building.npy'
    ordered = np.lib.format.open_memmap(building, mode='w+', dtype=np.float32, shape=original_order.shape)
    rng = np.random.default_rng(ca.stable_seed(record['id'], seed))
    keys = rng.random(len(record['labels']))
    seeds = rng.integers(0, 2**31 - 1, len(record['labels']), dtype=np.int64)
    sample = set(np.linspace(0, len(windows) - 1, min(36, len(windows)), dtype=int).tolist())
    lengths = windows.event_stop.to_numpy(np.int64) - windows.event_start.to_numpy(np.int64)
    if len(lengths):
        sample.add(int(np.argmax(lengths)))
        sample.add(int(np.argmin(lengths)))
    starts, stops = windows.event_start.to_numpy(np.int64), windows.event_stop.to_numpy(np.int64)
    branches = windows.branch.to_numpy()
    diagnostics = []
    checked = 0
    for row, (start, stop) in enumerate(zip(starts, stops)):
        labels = record['labels'][start:stop]
        n = len(labels)
        counts = np.bincount(labels, minlength=fmap.n_units)
        if transform == 'run_packets':
            out, packets, accepted, proposed, moved = shuffled_runs(labels, int(seeds[start]) if n else 0)
            if not np.array_equal(packet_signature(labels), packet_signature(out)):
                raise AssertionError('The per-unit maximal-run-length multiset changed')
        else:
            out = within_chunks(labels, keys[start:stop], 16)
            packets = accepted = proposed = moved = 0
            # A vectorized comparison retains each final partial chunk as well.
            padding = (-n) % 16
            original_chunks = np.pad(labels, (0, padding), constant_values=-1).reshape(-1, 16)
            transformed_chunks = np.pad(out, (0, padding), constant_values=-1).reshape(-1, 16)
            if not np.array_equal(np.sort(original_chunks, axis=1), np.sort(transformed_chunks, axis=1)):
                raise AssertionError('A within-chunk count changed')
        if not np.array_equal(counts, np.bincount(out, minlength=fmap.n_units)):
            raise AssertionError('A full-window channel count changed')
        expected = mapper.expectation(counts)
        ordered[row] = mapper.actual(out) - expected
        if transform == 'run_packets' and ordered[row, mapper.r1] != original_order[row, mapper.r1]:
            raise AssertionError('R1 changed despite preserving maximal same-label runs')
        if row in sample:
            reference_count, reference_order = fmap.from_labels(out)
            np.testing.assert_array_equal(ordered[row], reference_order.astype(np.float32))
            np.testing.assert_array_equal(reference_count.astype(np.float32), xn[row].toarray().ravel())
            np.testing.assert_array_equal(expected.astype(np.float32),
                                          reference_count[mapper.permutation_start:].astype(np.float32))
            checked += 1
        if branches[row] == 0:
            meta = windows.iloc[row]
            diagnostics.append({
                'record_id': record['id'], 'transform': transform, 'seed': seed,
                'block': meta.block, 'pair_id': meta.pair_id, 'tau': meta.tau,
                'n_events': n, 'run_packets': packets,
                'accepted_swaps': accepted, 'proposed_swaps': proposed,
                'moved_packets': moved,
                'label_fraction_changed': float(np.mean(labels != out)) if n else 0.,
                'R1_excess_original': float(original_order[row, mapper.r1]),
                'R1_excess_surrogate': float(ordered[row, mapper.r1]),
                'R2_excess_original': float(original_order[row, mapper.r2]),
                'R2_excess_surrogate': float(ordered[row, mapper.r2]),
            })
    ordered.flush()
    del ordered
    building.replace(path)
    pd.DataFrame(diagnostics).to_csv(directory / 'transform_diagnostics.csv', index=False)
    config = dict(signature)
    config.update({
        'counts_preserved_every_window': True,
        'original_count_features_reused': True,
        'uses_event_times_or_window_duration': False,
        'original_full_mapping_checked_on_windows': checked,
        'sample_mapping_agreement': 'Exact equality after original float32 storage, both count and order vectors',
        'preserves_per_unit_maximal_run_length_multiset': transform == 'run_packets',
        'preserves_R1_exactly': transform == 'run_packets',
        'same_label_packets_may_merge': False if transform == 'run_packets' else None,
        'proposals_per_packet': 20 if transform == 'run_packets' else None,
        'sampling_note': 'Symmetric random packet swaps with rejected same-label adjacencies; no claim of exact uniform mixing' if transform == 'run_packets' else 'Uniform independent permutation within each fixed event-index chunk',
        'chunk_length_events': 16 if transform == 'within16' else None,
        'interpretation': 'A specified statistical transformation, not a biological intervention',
        'feature_build_seconds': time.monotonic() - began,
    })
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    print(json.dumps({'control_features': transform, 'record_id': record['id'],
                      'windows': len(windows), 'seconds': config['feature_build_seconds']}), flush=True)
    return np.load(path, mmap_mode='r')
