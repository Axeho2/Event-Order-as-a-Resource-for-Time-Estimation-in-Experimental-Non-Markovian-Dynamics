#!/usr/bin/env python3
"""Apply a saved clock to counts (N) or untimed unit labels (Sigma).

Only NumPy and the local features module are needed; no fitting is performed.
Examples::

    python predict_clock.py N.npz --counts '[2, 1, 0]'
    python predict_clock.py Sigma.npz --labels '[0, 1, 0]'
    python predict_clock.py Sigma.npz --input observations.json

An input file can be a JSON array, JSON object with the appropriate ``counts``
or ``labels`` key, NPY array, or NPZ containing that key.  Array indices refer to
the fixed unit catalogue stored with the model.  No timestamp, reference time,
window duration, or window location is an inference input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .features import EventFeatures
except ImportError:
    from features import EventFeatures


class ClockEstimator:
    """Loaded coefficients, feature map, calibration metadata, and predictor.

    N models expose ``predict_counts(counts)``; Sigma models expose
    ``predict_labels(labels)``.  Calling the wrong method raises TypeError.
    Predictions are unconstrained calibrated estimates in seconds, so they
    are not clipped at zero.  The calibration metadata is available through
    ``metadata`` and the fixed unit order through ``unit_names``.
    """

    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as saved:
            required = {"coef", "intercept", "model", "feature_names",
                        "feature_metadata_json", "metadata_json"}
            missing = required.difference(saved.files)
            if missing:
                raise ValueError(f"model archive is missing: {', '.join(sorted(missing))}")
            self.model = str(saved["model"].item())
            self.coef = np.asarray(saved["coef"], dtype=np.float64).copy()
            self.intercept = float(saved["intercept"].item())
            saved_names = np.asarray(saved["feature_names"]).astype(str).tolist()
            self.feature_metadata = json.loads(str(saved["feature_metadata_json"].item()))
            self.metadata = json.loads(str(saved["metadata_json"].item()))
        if self.model not in ("N", "Sigma"):
            raise ValueError(f"unsupported clock model: {self.model!r}")
        if not isinstance(self.metadata, dict) or not isinstance(self.feature_metadata, dict):
            raise ValueError("model and feature metadata must be JSON objects")
        self.feature_map = EventFeatures.from_metadata(self.feature_metadata)
        self.n_units = self.feature_map.n_units
        self.unit_names = list(self.feature_map.unit_names)
        self.feature_names = list(self.feature_map.count_names)
        if self.model == "Sigma":
            self.feature_names += list(self.feature_map.order_names)
        if self.coef.shape != (len(self.feature_names),):
            raise ValueError("coefficient vector does not match the feature map")
        if not np.all(np.isfinite(self.coef)) or not np.isfinite(self.intercept):
            raise ValueError("model coefficients and intercept must be finite")
        if saved_names != self.feature_names:
            raise ValueError("saved feature order does not match the feature map")
        # clock_analysis.py caches feature matrices as float32 before fitting.
        # Apply exactly that rounding at deployment as well.  Original model
        # archives do not include this field, so their documented default is
        # supplied here without modifying the archive or its feature metadata.
        self.metadata.setdefault("feature_cache_dtype", "float32")
        if self.metadata["feature_cache_dtype"] not in ("float32", "float64"):
            raise ValueError("unsupported feature_cache_dtype in model metadata")
        self.feature_cache_dtype = np.dtype(self.metadata["feature_cache_dtype"])

    def _evaluate(self, features):
        rounded = features.astype(self.feature_cache_dtype).astype(np.float64)
        return float(rounded @ self.coef + self.intercept)

    def predict_counts(self, counts):
        """Estimate elapsed seconds from one count per fixed catalogue unit."""
        if self.model != "N":
            raise TypeError("a Sigma clock requires an ordered label sequence")
        return self._evaluate(self.feature_map.from_counts(counts))

    def predict_labels(self, labels):
        """Estimate elapsed seconds from an ordered, untimed unit-label list."""
        if self.model != "Sigma":
            raise TypeError("an N clock accepts counts only; use predict_counts")
        counts, ordered = self.feature_map.from_labels(labels)
        return self._evaluate(np.concatenate((counts, ordered)))

    def predict(self, observations):
        """Dispatch by model type: counts for N, ordered labels for Sigma."""
        if self.model == "N":
            return self.predict_counts(observations)
        return self.predict_labels(observations)


def load_model(path):
    """Return a ClockEstimator with its metadata and inference methods."""
    return ClockEstimator(path)


def load_observations(path, kind):
    """Read only the requested counts or labels array from an input file."""
    if kind not in ("counts", "labels"):
        raise ValueError("kind must be counts or labels")
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as source:
            if kind not in source.files:
                raise ValueError(f"input NPZ must contain an array named {kind!r}")
            return source[kind].copy()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            if kind not in data:
                raise ValueError(f"input JSON must contain {kind!r}")
            data = data[kind]
        return np.asarray(data)
    raise ValueError("input must be a .json, .npy, or .npz file")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_path", type=Path, help="saved N.npz or Sigma.npz model")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--counts", help="JSON count vector; N models only")
    source.add_argument("--labels", help="JSON ordered integer labels; Sigma models only")
    source.add_argument("--input", type=Path, help="JSON, NPY, or NPZ observation file")
    parser.add_argument("--metadata", action="store_true", help="also show model metadata and unit names")
    args = parser.parse_args(argv)
    try:
        estimator = load_model(args.model_path)
        kind = "counts" if estimator.model == "N" else "labels"
        if args.input is not None:
            observations = load_observations(args.input, kind)
        else:
            raw = args.counts if kind == "counts" else args.labels
            if raw is None:
                raise ValueError(f"{estimator.model} models require --{kind}")
            observations = np.asarray(json.loads(raw))
        prediction = estimator.predict(observations)
        result = {"model": estimator.model, "estimated_seconds": prediction,
                  "n_units": estimator.n_units,
                  "event_count": int(observations.sum()) if kind == "counts" else len(observations),
                  "feature_cache_dtype": estimator.feature_cache_dtype.name}
        if args.metadata:
            result["metadata"] = estimator.metadata
            result["unit_names"] = estimator.unit_names
            result["feature_hash"] = estimator.feature_metadata["feature_hash"]
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
