#!/usr/bin/env python3
"""Compare two saved clocks on the same untimed event-label record.

Usage:
    python example_prediction.py N.npz Sigma.npz --labels '[0, 1, 0, 2]'
    python example_prediction.py N.npz Sigma.npz --input observed_labels.npy

Use matching models from the same recording and calibration split.  The input
contains only integer labels in the models' stored unit order.  This example
counts those labels for N and preserves their sequence for Sigma.
"""
import argparse
import json

import numpy as np

try:
    from .predict_clock import load_model, load_observations
except ImportError:
    from predict_clock import load_model, load_observations


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("n_model")
    parser.add_argument("sigma_model")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--labels", help="JSON array of ordered integer unit labels")
    source.add_argument("--input", help="JSON, NPY, or NPZ label file")
    args = parser.parse_args()
    try:
        n_clock, sigma_clock = load_model(args.n_model), load_model(args.sigma_model)
        if n_clock.model != "N" or sigma_clock.model != "Sigma":
            raise ValueError("provide the N model first and Sigma model second")
        if n_clock.feature_metadata["feature_hash"] != sigma_clock.feature_metadata["feature_hash"]:
            raise ValueError("the two models use different unit catalogues or feature maps")
        labels = (load_observations(args.input, "labels") if args.input
                  else np.asarray(json.loads(args.labels)))
        sigma_prediction = sigma_clock.predict_labels(labels)  # Also validates label indices.
        counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_clock.n_units)
        print(json.dumps({"estimated_seconds": {"N": n_clock.predict_counts(counts),
                                                "Sigma": sigma_prediction},
                          "event_count": len(labels), "n_units": n_clock.n_units}, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
