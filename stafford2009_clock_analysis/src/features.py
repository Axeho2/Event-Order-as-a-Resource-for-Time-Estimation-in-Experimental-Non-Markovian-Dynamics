"""Count and ordered-event features for an experimentally calibrated clock.

The public predictor accepts unit labels only.  No feature receives a timestamp,
window duration, physical-time bin, or recording position.  Spatial maps are
fixed using the complete unit catalogue before any windows are constructed.
Every ordered feature is centred by its exact expectation under a uniform
permutation of the labels at fixed counts; those expectations also appear in
the count-only feature vector.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
GRID4_PAIR_LAGS = (8, 32, 128, 512)
SCHEMA = "stafford2009_event_features"
FEATURE_VERSION = 1


class EventFeatures:
    """A fixed, serializable map from unit labels to clock features.

    ``positions`` is an (n_units, 2) catalogue.  Integer label ``i`` refers to
    row ``i`` throughout training and deployment.  Each nonconstant spatial
    coordinate is mapped to [0, 1]; a constant coordinate maps to 0.5.

    ``from_labels`` returns the count-only vector and additional order vector,
    with dimensions ``3*n_units + 1052`` and ``534``, respectively.  A Sigma
    predictor concatenates these two vectors; an N predictor uses the first.
    """

    def __init__(self, positions, unit_names=None, seed=18273):
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) == 0:
            raise ValueError("positions must have shape (n_units, 2), n_units > 0")
        if not np.all(np.isfinite(positions)):
            raise ValueError("positions must contain finite coordinates")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be a nonnegative integer")
        if int(seed) < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.positions = positions.copy()
        self.n_units = len(positions)
        self.seed = int(seed)
        if unit_names is None:
            self.unit_names = [str(i) for i in range(self.n_units)]
        else:
            if isinstance(unit_names, (str, bytes)):
                raise TypeError("unit_names must be a sequence, not a string")
            self.unit_names = [str(name) for name in unit_names]
            if len(self.unit_names) != self.n_units:
                raise ValueError("unit_names must match the positions catalogue")
            if len(set(self.unit_names)) != self.n_units:
                raise ValueError("unit_names must be unique")

        low = self.positions.min(axis=0)
        span = self.positions.max(axis=0) - low
        if not np.all(np.isfinite(span)):
            raise ValueError("coordinate range is too large")
        self.normalized_positions = np.full_like(self.positions, 0.5)
        nonconstant = span > 0
        self.normalized_positions[:, nonconstant] = (
            (self.positions[:, nonconstant] - low[nonconstant]) / span[nonconstant]
        )
        self.grid4 = self._grid_map(2)
        self.grid16 = self._grid_map(4)
        self.grid64 = self._grid_map(8)
        rng = np.random.default_rng(self.seed)
        self.count_projection = rng.choice([-1.0, 1.0], size=(24, self.n_units))
        self.hash64 = rng.integers(0, 64, size=self.n_units, dtype=np.int64)
        self.count_names, self.order_names = self._feature_names()

    def _grid_map(self, side):
        cell = np.minimum((self.normalized_positions * side).astype(np.int64), side - 1)
        return cell[:, 0] * side + cell[:, 1]

    def _feature_names(self):
        count = [f"unit_{transform}_{name}"
                 for transform in ("count", "sqrt_count", "log1p_count")
                 for name in self.unit_names]
        count += ["total_count", "sqrt_count", "log1p_count", "count_squared",
                  "distinct", "distinct_fraction", "entropy", "count_times_entropy",
                  "sum_count_squared", "collision_fraction", "max_count", "max_fraction",
                  "sum_sqrt_counts", "sum_log1p_counts"]
        for threshold in (2, 4, 8, 16):
            count += [f"units_ge_{threshold}", f"fraction_ge_{threshold}"]
        for size in (16, 64):
            for transform in ("raw", "sqrt", "log1p", "fraction", "fraction_squared"):
                count += [f"grid{size}_{transform}_{k}" for k in range(size)]
        for transform in ("signed", "fraction", "fraction_squared", "signed_times_logN"):
            count += [f"count_projection_{transform}_{k}" for k in range(24)]

        stems = [f"adjacent_grid16_{a}_{b}" for a in range(16) for b in range(16)]
        for lag in GRID4_PAIR_LAGS:
            stems += [f"lag{lag}_grid4_{a}_{b}" for a in range(4) for b in range(4)]
        for lag in LAGS:
            stems += [f"repeat_lag{lag}", f"displacement_lag{lag}"]
        stems += [f"quarter{q}_grid16_{k}" for q in range(4) for k in range(16)]
        stems += [f"half{q}_unithash64_{k}" for q in range(2) for k in range(64)]
        count += [f"perm_expected_{stem}" for stem in stems]
        order = [f"{stem}_excess" for stem in stems]
        return count, order

    def _validate_labels(self, labels):
        labels = np.asarray(labels)
        if labels.ndim != 1:
            raise ValueError("labels must be one-dimensional")
        if labels.size == 0:
            return np.empty(0, dtype=np.int64)
        if labels.dtype.kind not in "iu":
            raise TypeError("labels must contain integer unit indices")
        if labels.min() < 0 or labels.max() >= self.n_units:
            raise ValueError("a label falls outside the fixed unit catalogue")
        return labels.astype(np.int64, copy=False)

    def _validate_counts(self, counts):
        values = np.asarray(counts)
        if values.ndim != 1 or len(values) != self.n_units:
            raise ValueError("counts must have one entry per catalogue unit")
        if values.dtype.kind not in "biuf":
            raise TypeError("counts must be real, nonnegative integers")
        values = values.astype(np.float64, copy=False)
        if (not np.all(np.isfinite(values)) or np.any(values < 0)
                or np.any(values != np.floor(values))):
            raise ValueError("counts must be finite, nonnegative integers")
        if values.sum() > 2**53:
            raise ValueError("total count exceeds exact float64 integer precision")
        return values

    def _count_features(self, counts):
        """Return N features and the same centring vector used for Sigma."""
        n = int(counts.sum())
        denom = max(n, 1)
        occupied = counts > 0
        values = counts[occupied]
        p = values / denom
        entropy = float(-np.dot(p, np.log(p))) if n else 0.0
        s2 = float(np.dot(values, values))
        maximum = float(values.max()) if n else 0.0
        global_features = [n, np.sqrt(n), np.log1p(n), float(n) * n,
                           len(values), len(values) / denom, entropy, n * entropy,
                           s2, s2 / denom**2, maximum, maximum / denom,
                           float(np.sqrt(values).sum()), float(np.log1p(values).sum())]
        for threshold in (2, 4, 8, 16):
            number = int(np.count_nonzero(values >= threshold))
            global_features.extend([number, number / denom])

        c4 = np.bincount(self.grid4, weights=counts, minlength=4)
        c16 = np.bincount(self.grid16, weights=counts, minlength=16)
        c64 = np.bincount(self.grid64, weights=counts, minlength=64)
        chash = np.bincount(self.hash64, weights=counts, minlength=64)
        parts = [counts, np.sqrt(counts), np.log1p(counts), np.asarray(global_features)]
        for grouped in (c16, c64):
            fraction = grouped / denom
            parts.extend((grouped, np.sqrt(grouped), np.log1p(grouped), fraction,
                          fraction**2))
        projection = self.count_projection @ counts
        fraction = projection / denom
        parts.extend((projection, fraction, fraction**2, projection * np.log1p(n)))

        expectations = []
        for lag, grouped in [(1, c16)] + [(lag, c4) for lag in GRID4_PAIR_LAGS]:
            npairs = max(n - lag, 0)
            if n > 1 and npairs:
                expected = (np.outer(grouped, grouped) - np.diag(grouped))
                expected *= npairs / (float(n) * (n - 1))
            else:
                expected = np.zeros((len(grouped), len(grouped)), dtype=np.float64)
            expectations.append(expected.ravel())

        if n > 1:
            repeat_probability = np.dot(counts, counts - 1) / (float(n) * (n - 1))
            centre = (counts @ self.normalized_positions) / n
            distance2 = np.sum((self.normalized_positions - centre)**2, axis=1)
            mean_distance2 = 2 * np.dot(counts, distance2) / (n - 1)
        else:
            repeat_probability = mean_distance2 = 0.0
        npairs = np.maximum(n - np.asarray(LAGS), 0)
        expectations.append(np.column_stack((npairs * repeat_probability,
                                             npairs * mean_distance2)).ravel())

        # Partitions depend on event index, not elapsed time.  Their exact
        # expectations include rounding when n is not divisible by 4 or 2.
        quarters = np.diff(np.arange(5, dtype=np.int64) * n // 4)
        halves = np.diff(np.arange(3, dtype=np.int64) * n // 2)
        expectations.append((quarters[:, None] / denom * c16[None, :]).ravel())
        expectations.append((halves[:, None] / denom * chash[None, :]).ravel())
        expected_order = np.concatenate(expectations).astype(np.float64, copy=False)
        parts.append(expected_order)
        return np.concatenate(parts).astype(np.float64, copy=False), expected_order

    def from_counts(self, counts):
        """Return exactly the N vector used by ``from_labels``."""
        counts = self._validate_counts(counts)
        return self._count_features(counts)[0]

    def from_labels(self, labels):
        """Return ``(N_features, additional_order_features)`` from labels only."""
        labels = self._validate_labels(labels)
        n = len(labels)
        counts = np.bincount(labels, minlength=self.n_units).astype(np.float64)
        count_features, expected_order = self._count_features(counts)
        seq16, seq4 = self.grid16[labels], self.grid4[labels]
        actual = []
        for lag, sequence, size in [(1, seq16, 16)] + [
                (lag, seq4, 4) for lag in GRID4_PAIR_LAGS]:
            if n > lag:
                actual.append(np.bincount(sequence[:-lag] * size + sequence[lag:],
                                          minlength=size * size).astype(np.float64))
            else:
                actual.append(np.zeros(size * size, dtype=np.float64))

        positions = self.normalized_positions[labels]
        recurrence_distance = np.zeros((len(LAGS), 2), dtype=np.float64)
        for row, lag in enumerate(LAGS):
            if n > lag:
                recurrence_distance[row, 0] = np.count_nonzero(labels[:-lag] == labels[lag:])
                recurrence_distance[row, 1] = np.sum((positions[:-lag] - positions[lag:])**2)
        actual.append(recurrence_distance.ravel())
        bounds = np.arange(5, dtype=np.int64) * n // 4
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            actual.append(np.bincount(seq16[lo:hi], minlength=16).astype(np.float64))
        hashseq = self.hash64[labels]
        bounds = np.arange(3, dtype=np.int64) * n // 2
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            actual.append(np.bincount(hashseq[lo:hi], minlength=64).astype(np.float64))
        return count_features, np.concatenate(actual) - expected_order

    @staticmethod
    def _metadata_hash(metadata):
        payload = {key: value for key, value in metadata.items() if key != "feature_hash"}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        """Persist actual maps and projections, not just an RNG recipe."""
        metadata = {
            "schema": SCHEMA, "feature_version": FEATURE_VERSION,
            "n_units": self.n_units, "seed": self.seed,
            "positions": self.positions.tolist(), "unit_names": list(self.unit_names),
            "normalized_positions": self.normalized_positions.tolist(),
            "grid4": self.grid4.tolist(), "grid16": self.grid16.tolist(),
            "grid64": self.grid64.tolist(), "hash64": self.hash64.tolist(),
            "count_projection": self.count_projection.tolist(),
            "lags": list(LAGS), "grid4_pair_lags": list(GRID4_PAIR_LAGS),
            "count_names": list(self.count_names), "order_names": list(self.order_names),
            "n_count_features": len(self.count_names), "n_order_features": len(self.order_names),
        }
        metadata["feature_hash"] = self._metadata_hash(metadata)
        return metadata

    @classmethod
    def from_metadata(cls, metadata):
        """Reconstruct the exact feature map of a saved, deployed estimator."""
        if metadata.get("schema") != SCHEMA or metadata.get("feature_version") != FEATURE_VERSION:
            raise ValueError("unsupported event-feature schema or version")
        if metadata.get("feature_hash") != cls._metadata_hash(metadata):
            raise ValueError("event-feature metadata checksum mismatch")
        if tuple(metadata["lags"]) != LAGS or tuple(metadata["grid4_pair_lags"]) != GRID4_PAIR_LAGS:
            raise ValueError("metadata uses a different event-lag basis")
        obj = cls(metadata["positions"], metadata["unit_names"], metadata["seed"])
        if metadata["n_units"] != obj.n_units:
            raise ValueError("inconsistent catalogue size")
        for field in ("normalized_positions", "grid4", "grid16", "grid64"):
            saved = np.asarray(metadata[field])
            expected = getattr(obj, field)
            if saved.shape != expected.shape or not np.array_equal(saved, expected):
                raise ValueError(f"inconsistent saved spatial map: {field}")
        hash64 = np.asarray(metadata["hash64"])
        if (hash64.shape != (obj.n_units,) or hash64.dtype.kind not in "iu"
                or np.any(hash64 < 0) or np.any(hash64 >= 64)):
            raise ValueError("invalid saved unit hash map")
        projection = np.asarray(metadata["count_projection"], dtype=np.float64)
        if (projection.shape != (24, obj.n_units)
                or not np.all((projection == -1.0) | (projection == 1.0))):
            raise ValueError("invalid saved count projection")
        obj.hash64 = hash64.astype(np.int64, copy=True)
        obj.count_projection = projection.copy()
        if (metadata["count_names"] != obj.count_names
                or metadata["order_names"] != obj.order_names
                or metadata["n_count_features"] != len(obj.count_names)
                or metadata["n_order_features"] != len(obj.order_names)):
            raise ValueError("inconsistent saved feature names or dimensions")
        return obj
