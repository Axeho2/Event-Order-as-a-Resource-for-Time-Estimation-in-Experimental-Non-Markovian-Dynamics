#!/usr/bin/env python3
"""Summarize complete five-fold clock results without pooling animals.

Only run/record/tau pairs for which BOTH N and Sigma metrics report five folds
enter analysis tables.  Partial runs remain visible in run_status.csv.
Genotype summaries describe recording files; no genotype bootstrap is applied.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

try:
    import numpy as np
    import pandas as pd
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                           "research_dataset_candidates/python_dependencies"))
    import numpy as np
    import pandas as pd


RUNS = ["main", "shuffle", "delta0.1", "ties"]
MODELS = ["N", "Sigma"]
KEYS = ["run", "record_id", "tau"]
META_COLUMNS = ["record_id", "genotype", "region", "date", "session_on_date",
                "genotype_date_group", "units", "spikes", "duration", "total_rate_Hz",
                "max_unit_rate_Hz", "figure_label", "figure_order"]
METRIC_BASE = KEYS + ["duration_index", "model", "n_test", "n_clusters", "n_folds",
                     "mean_prediction", "relative_bias", "variance", "response_slope", "J", "mse",
                     "empty_fraction", "negative_fraction", "response_identified",
                     "calibration_within_10percent", "complete_five_folds"]
COMPARISON_BASE = KEYS + ["J_N", "J_Sigma", "J_ratio", "J_ratio_lo", "J_ratio_hi",
                         "variance_ratio", "variance_reduction", "mse_ratio", "N_bias", "Sigma_bias",
                         "N_slope", "Sigma_slope", "empty_fraction", "both_responses_identified",
                         "both_calibrated_10percent", "n_folds_N", "n_folds_Sigma", "complete_five_folds"]
FOLD_BASE = KEYS + ["fold", "model", "n_test", "mean_prediction", "relative_bias",
                   "variance", "response_slope", "J", "complete_five_folds"]
DECOMPOSITION_BASE = KEYS + ["model", "n_test", "n_folds", "pooled_mean", "pooled_sample_variance",
                            "within_population_variance", "between_population_variance", "sample_factor",
                            "within_sample_component", "between_sample_component", "between_fraction",
                            "variance_identity_absolute_error", "reported_variance", "reported_variance_relative_error"]
POOLED_FOLD_BASE = KEYS + ["pooled_J_N", "pooled_J_Sigma", "pooled_J_ratio", "pooled_J_ratio_lo",
                          "pooled_J_ratio_hi", "median_fold_J_ratio", "fold_J_ratio_q25", "fold_J_ratio_q75",
                          "n_folds", "n_fold_gain_gt1", "within_diagnostic_J_ratio",
                          "N_between_fraction", "Sigma_between_fraction"]
CONTROL_BASE = ["record_id", "tau", "control_run", "main_J_ratio", "main_J_ratio_lo", "main_J_ratio_hi",
                "control_J_ratio", "control_J_ratio_lo", "control_J_ratio_hi", "gain_ratio_control_over_main"]


def atomic_csv(path, frame):
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def atomic_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


def as_bool(value):
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.lower().strip() in {"true", "1", "yes"}
    return bool(value)


def safe_ratio(a, b):
    if not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return np.nan
    return float(a / b)


def read_csv(path, warnings):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, EOFError) as error:
        warnings.append(f"Could not read in-progress file {path}: {error}")
        return pd.DataFrame()


def to_records(frame):
    # pandas JSON serialization converts nonfinite numbers and missing values to null.
    return json.loads(frame.to_json(orient="records"))


def concat(frames, columns):
    if frames:
        return pd.concat(frames, ignore_index=True, sort=False)
    return pd.DataFrame(columns=list(dict.fromkeys(columns)))


def attach_meta(frame, metadata):
    if "record_id" not in frame:
        frame["record_id"] = pd.Series(dtype=str)
    wanted = [x for x in META_COLUMNS if x in metadata and x not in frame.columns]
    wanted = ["record_id"] + [x for x in wanted if x != "record_id"]
    out = frame.merge(metadata[wanted], on="record_id", how="left", validate="many_to_one")
    order = [x for x in ["run", "figure_order", "tau", "fold", "model", "control_run"] if x in out]
    return out.sort_values(order, kind="stable").reset_index(drop=True) if order else out


def load_complete_run(root, run, record_id, durations, protocol, warnings):
    directory = root / "results" / run / record_id
    status = {"run": run, "record_id": record_id, "directory_exists": directory.exists(),
              "expected_taus": len(durations), "complete_taus": 0, "record_complete": False,
              "state": "not_started", "available_N_fit_checkpoints": 0,
              "available_Sigma_fit_checkpoints": 0, "available_metric_rows": 0,
              "predictions_available": (directory / "predictions.csv.gz").exists()}
    if not directory.exists():
        return [], [], [], status
    for model in MODELS:
        status[f"available_{model}_fit_checkpoints"] = len(list(directory.glob(f"fold*_{model}_fit.json")))
    metric = read_csv(directory / "metrics.csv", warnings)
    comparison = read_csv(directory / "comparison.csv", warnings)
    folds = read_csv(directory / "fold_metrics.csv", warnings)
    status["available_metric_rows"] = len(metric)
    status["state"] = "in_progress"
    if metric.empty or not {"n_folds", "tau", "model", "record_id"}.issubset(metric.columns):
        return [], [], [], status
    if not (metric.record_id.astype(str) == record_id).all():
        warnings.append(f"Record ID mismatch in {directory / 'metrics.csv'}")
        status["state"] = "invalid_metadata"
        return [], [], [], status
    metric, comparison, folds = metric.copy(), comparison.copy(), folds.copy()
    for frame in [metric, comparison, folds]:
        if not frame.empty:
            frame["run"] = run
            frame["record_id"] = record_id
    accepted_m, accepted_c, accepted_f, complete = [], [], [], []
    for tau in durations:
        m = metric[np.isclose(metric.tau, tau, rtol=0, atol=1e-9)].copy()
        if len(m) != 2 or set(m.model) != set(MODELS) or not (m.n_folds == 5).all():
            continue
        c = comparison[np.isclose(comparison.tau, tau, rtol=0, atol=1e-9)].copy() if "tau" in comparison else pd.DataFrame()
        f = folds[np.isclose(folds.tau, tau, rtol=0, atol=1e-9)].copy() if "tau" in folds else pd.DataFrame()
        if len(c) != 1 or len(f) != 10:
            warnings.append(f"Waiting for synchronized five-fold summary files: {run}/{record_id}, tau={tau:g}")
            continue
        if any(set(f.loc[f.model == model, "fold"].astype(int)) != set(range(5)) for model in MODELS):
            warnings.append(f"Invalid fold IDs: {run}/{record_id}, tau={tau:g}")
            continue
        m = m.set_index("model", drop=False)
        if any(not np.isclose(float(c[f"J_{model}"].iloc[0]), float(m.loc[model, "J"]),
                              rtol=1e-7, atol=1e-12, equal_nan=True) for model in MODELS):
            warnings.append(f"Waiting for matching metric/comparison snapshot: {run}/{record_id}, tau={tau:g}")
            continue
        bootstrap_total = int(c["bootstrap_total"].iloc[0]) if "bootstrap_total" in c else int(protocol["bootstrap_replicates"])
        for model in MODELS:
            if "bootstrap_reliable" not in m or pd.isna(m.loc[model, "bootstrap_reliable"]):
                m.loc[model, "bootstrap_reliable"] = float(m.loc[model, "J_bootstrap_valid"]) >= .95 * bootstrap_total
            m.loc[model, "bootstrap_reliable"] = as_bool(m.loc[model, "bootstrap_reliable"])
            m.loc[model, "response_identified"] = as_bool(m.loc[model, "response_identified"])
            m.loc[model, "calibration_within_10percent"] = abs(float(m.loc[model, "relative_bias"])) <= .1
            prefix_columns = ["n_test", "variance", "mse", "mean_prediction", "negative_fraction",
                              "J_over_activity", "mean_activity", "response_slope_lo", "response_slope_hi",
                              "relative_bias_lo", "relative_bias_hi", "bootstrap_reliable",
                              "response_identified", "calibration_within_10percent"]
            for column in prefix_columns:
                if column in m:
                    c[f"{model}_{column}"] = m.loc[model, column]
            c[f"n_folds_{model}"] = int(m.loc[model, "n_folds"])
        c["bootstrap_reliable"] = float(c["bootstrap_valid"].iloc[0]) >= .95 * bootstrap_total
        c["both_responses_identified"] = all(as_bool(m.loc[model, "response_identified"]) for model in MODELS)
        c["both_calibrated_10percent"] = all(as_bool(m.loc[model, "calibration_within_10percent"]) for model in MODELS)
        c["both_response_and_calibration_flags"] = c.both_responses_identified & c.both_calibrated_10percent
        c["gain_gt1"] = c.J_ratio > 1
        c["gain_ci_lo_gt1"] = c.J_ratio_lo > 1
        for frame in [m, c, f]:
            frame["tau"] = float(tau)
            frame["complete_five_folds"] = True
            frame["primary_run"] = run == "main"
        accepted_m.append(m.reset_index(drop=True))
        accepted_c.append(c)
        accepted_f.append(f)
        complete.append(float(tau))
    status["complete_taus"] = len(complete)
    status["complete_tau_values"] = json.dumps(complete)
    status["record_complete"] = len(complete) == len(durations)
    if status["record_complete"]:
        status["state"] = "complete"
    elif complete:
        status["state"] = "partially_summarized"
    return accepted_m, accepted_c, accepted_f, status


def describe_values(row, name, values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    row[f"{name}_finite_n"] = len(values)
    if not len(values):
        for suffix in ["median", "q25", "q75", "iqr", "min", "max"]:
            row[f"{name}_{suffix}"] = np.nan
        return
    q25, med, q75 = np.quantile(values, [.25, .5, .75])
    row.update({f"{name}_median": med, f"{name}_q25": q25, f"{name}_q75": q75,
                f"{name}_iqr": q75 - q25, f"{name}_min": values.min(), f"{name}_max": values.max()})


def genotype_summary(comparisons):
    rows = []
    for (run, genotype, tau), group in comparisons.groupby(["run", "genotype", "tau"], sort=True):
        flags = group.both_responses_identified.map(as_bool)
        calibrated = group.both_calibrated_10percent.map(as_bool)
        reliable = group.bootstrap_reliable.map(as_bool)
        row = {"run": run, "genotype": genotype, "tau": tau, "n_records": len(group),
               "n_gain_gt1": int((group.J_ratio > 1).sum()),
               "n_ci_lo_gt1": int((group.J_ratio_lo > 1).sum()),
               "n_ci_lo_gt1_reliable": int(((group.J_ratio_lo > 1) & reliable).sum()),
               "n_both_responses_identified": int(flags.sum()),
               "n_both_calibrated_10percent": int(calibrated.sum()),
               "n_both_response_and_calibration_flags": int((flags & calibrated).sum()),
               "n_gain_gt1_and_both_flags": int(((group.J_ratio > 1) & flags & calibrated).sum()),
               "n_ci_lo_gt1_and_both_flags": int(((group.J_ratio_lo > 1) & flags & calibrated & reliable).sum()),
               "n_bootstrap_reliable": int(reliable.sum()),
               "record_ids": json.dumps(group.record_id.tolist())}
        for model in MODELS:
            row[f"n_{model}_calibrated_10percent"] = int(group[f"{model}_calibration_within_10percent"].map(as_bool).sum())
            row[f"n_{model}_response_identified"] = int(group[f"{model}_response_identified"].map(as_bool).sum())
        for column in ["J_N", "J_Sigma", "J_ratio", "mse_ratio", "variance_reduction", "variance_ratio",
                       "empty_fraction", "N_bias", "Sigma_bias", "N_slope", "Sigma_slope",
                       "N_mse", "Sigma_mse", "N_variance", "Sigma_variance",
                       "N_negative_fraction", "Sigma_negative_fraction", "N_J_over_activity", "Sigma_J_over_activity"]:
            if column in group:
                describe_values(row, column, group[column])
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["run", "genotype", "tau", "n_records",
                        "J_N_median", "J_Sigma_median", "J_ratio_median", "J_ratio_q25", "J_ratio_q75",
                        "mse_ratio_median", "variance_reduction_median", "n_gain_gt1", "n_ci_lo_gt1"])


def fold_comparisons(folds):
    rows = []
    for key, group in folds.groupby(KEYS + ["fold"], sort=True):
        if len(group) != 2 or set(group.model) != set(MODELS):
            continue
        by_model = group.set_index("model")
        n, s = by_model.loc["N"], by_model.loc["Sigma"]
        row = dict(zip(KEYS + ["fold"], key))
        row.update({"J_N": n.J, "J_Sigma": s.J, "J_ratio": safe_ratio(s.J, n.J),
                    "variance_N": n.variance, "variance_Sigma": s.variance,
                    "variance_ratio": safe_ratio(n.variance, s.variance),
                    "variance_reduction": 1 - safe_ratio(s.variance, n.variance),
                    "N_slope": n.response_slope, "Sigma_slope": s.response_slope,
                    "N_bias": n.relative_bias, "Sigma_bias": s.relative_bias,
                    "N_mean_prediction": n.mean_prediction, "Sigma_mean_prediction": s.mean_prediction,
                    "N_n_test": int(n.n_test), "Sigma_n_test": int(s.n_test),
                    "both_positive_response_slopes": bool(n.response_slope > 0 and s.response_slope > 0),
                    "both_calibrated_10percent": bool(abs(n.relative_bias) <= .1 and abs(s.relative_bias) <= .1),
                    "complete_five_folds": True})
        # Empirical MSE differs from sample variance by the ddof factor and squared bias.
        n_mse = n.variance * (n.n_test - 1) / n.n_test + (n.mean_prediction - n.tau) ** 2
        s_mse = s.variance * (s.n_test - 1) / s.n_test + (s.mean_prediction - s.tau) ** 2
        row.update({"N_mse": n_mse, "Sigma_mse": s_mse, "mse_ratio": safe_ratio(n_mse, s_mse)})
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=KEYS + ["fold", "J_N", "J_Sigma", "J_ratio"])


def variance_decomposition(root, metrics, warnings):
    rows = []
    for (run, record_id), group_metrics in metrics.groupby(["run", "record_id"], sort=True):
        path = root / "results" / run / record_id / "predictions.csv.gz"
        if not path.exists():
            warnings.append(f"Missing center predictions for variance decomposition: {run}/{record_id}")
            continue
        try:
            pred = pd.read_csv(path, usecols=["tau", "branch", "prediction", "model", "fold"])
        except (OSError, EOFError, ValueError, pd.errors.ParserError) as error:
            warnings.append(f"Could not read center predictions {path}: {error}")
            continue
        pred = pred[pred.branch == 0]
        for _, metric in group_metrics.iterrows():
            tau, model = float(metric.tau), str(metric.model)
            g = pred[np.isclose(pred.tau, tau, rtol=0, atol=1e-9) & (pred.model == model)]
            if g.fold.nunique() != 5 or len(g) != int(metric.n_test):
                warnings.append(f"Prediction/metric snapshot differs: {run}/{record_id}/{model}, tau={tau:g}")
                continue
            values = g.prediction.to_numpy(dtype=float)
            if not np.isfinite(values).all():
                warnings.append(f"Nonfinite center predictions: {run}/{record_id}/{model}, tau={tau:g}")
                continue
            total = len(values)
            mean = float(values.mean())
            pooled_pop = float(np.var(values, ddof=0))
            within_pop = between_pop = 0.
            fold_means, fold_sizes, fold_pop_variances = {}, {}, {}
            for fold, chunk in g.groupby("fold", sort=True):
                x = chunk.prediction.to_numpy(dtype=float)
                mu, var = float(x.mean()), float(np.var(x, ddof=0))
                weight = len(x) / total
                within_pop += weight * var
                between_pop += weight * (mu - mean) ** 2
                fold_means[str(int(fold))] = mu
                fold_sizes[str(int(fold))] = len(x)
                fold_pop_variances[str(int(fold))] = var
            factor = total / (total - 1)
            pooled = pooled_pop * factor
            within, between = within_pop * factor, between_pop * factor
            error = abs(pooled - within - between)
            if not np.isclose(pooled, within + between, rtol=2e-12, atol=1e-10):
                raise AssertionError(f"Variance identity failed: {run}/{record_id}/{model}/{tau}")
            reported = float(metric.variance)
            relative_error = safe_ratio(pooled - reported, reported)
            if not np.isclose(pooled, reported, rtol=1e-7, atol=1e-9):
                warnings.append(f"Center-prediction variance differs from reported variance: {run}/{record_id}/{model}/{tau}: {relative_error:g}")
            rows.append({"run": run, "record_id": record_id, "tau": tau, "model": model,
                         "n_test": total, "n_folds": g.fold.nunique(), "pooled_mean": mean,
                         "pooled_population_variance": pooled_pop, "pooled_sample_variance": pooled,
                         "within_population_variance": within_pop, "between_population_variance": between_pop,
                         "sample_factor": factor, "within_sample_component": within,
                         "between_sample_component": between, "between_fraction": safe_ratio(between, pooled),
                         "within_pooled_df_variance": within_pop * total / (total - g.fold.nunique()),
                         "variance_identity_absolute_error": error, "reported_variance": reported,
                         "reported_variance_relative_error": relative_error,
                         "fold_mean_min": min(fold_means.values()), "fold_mean_max": max(fold_means.values()),
                         "fold_mean_range_over_tau": (max(fold_means.values()) - min(fold_means.values())) / tau,
                         "fold_means_json": json.dumps(fold_means), "fold_sizes_json": json.dumps(fold_sizes),
                         "fold_population_variances_json": json.dumps(fold_pop_variances),
                         "diagnostic_J_using_within_component": safe_ratio(tau * tau * metric.response_slope ** 2, within),
                         "complete_five_folds": True})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=DECOMPOSITION_BASE)


def pooled_fold_comparison(comparisons, fold_pairs, decompositions):
    rows = []
    for _, pooled in comparisons.iterrows():
        select = ((fold_pairs.run == pooled.run) & (fold_pairs.record_id == pooled.record_id) &
                  np.isclose(fold_pairs.tau, pooled.tau, rtol=0, atol=1e-9))
        group = fold_pairs[select].sort_values("fold")
        if len(group) != 5:
            continue
        ratios = group.J_ratio.to_numpy(dtype=float)
        finite = np.isfinite(ratios)
        row = {"run": pooled.run, "record_id": pooled.record_id, "tau": pooled.tau,
               "pooled_J_N": pooled.J_N, "pooled_J_Sigma": pooled.J_Sigma,
               "pooled_J_ratio": pooled.J_ratio, "pooled_J_ratio_lo": pooled.J_ratio_lo,
               "pooled_J_ratio_hi": pooled.J_ratio_hi, "pooled_variance_ratio": pooled.variance_ratio,
               "pooled_mse_ratio": pooled.mse_ratio, "n_folds": len(group),
               "n_finite_fold_gains": int(finite.sum()), "n_fold_gain_gt1": int(np.sum(ratios[finite] > 1)),
               "n_folds_both_positive_slopes": int(group.both_positive_response_slopes.map(as_bool).sum()),
               "n_folds_both_calibrated_10percent": int(group.both_calibrated_10percent.map(as_bool).sum()),
               "fold_J_ratios_json": json.dumps({str(int(f)): float(v) if np.isfinite(v) else None
                                                 for f, v in zip(group.fold, ratios)}),
               "both_responses_identified": pooled.both_responses_identified,
               "both_calibrated_10percent": pooled.both_calibrated_10percent}
        if finite.any():
            q25, med, q75 = np.quantile(ratios[finite], [.25, .5, .75])
            row.update({"median_fold_J_ratio": med, "fold_J_ratio_q25": q25,
                        "fold_J_ratio_q75": q75, "min_fold_J_ratio": ratios[finite].min(),
                        "max_fold_J_ratio": ratios[finite].max(),
                        "count_weighted_mean_fold_J_ratio": float(np.average(ratios[finite], weights=group.N_n_test.to_numpy()[finite]))})
        ds = decompositions[(decompositions.run == pooled.run) &
                            (decompositions.record_id == pooled.record_id) &
                            np.isclose(decompositions.tau, pooled.tau, rtol=0, atol=1e-9)]
        if len(ds) == 2:
            ds = ds.set_index("model")
            for model in MODELS:
                for col in ["within_sample_component", "between_sample_component", "between_fraction",
                            "pooled_sample_variance", "fold_mean_range_over_tau"]:
                    row[f"{model}_{col}"] = ds.loc[model, col]
            row["within_component_variance_ratio"] = safe_ratio(ds.loc["N", "within_sample_component"], ds.loc["Sigma", "within_sample_component"])
            row["within_component_variance_reduction"] = 1 - safe_ratio(ds.loc["Sigma", "within_sample_component"], ds.loc["N", "within_sample_component"])
            row["within_diagnostic_J_ratio"] = safe_ratio(ds.loc["Sigma", "diagnostic_J_using_within_component"],
                                                          ds.loc["N", "diagnostic_J_using_within_component"])
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=POOLED_FOLD_BASE)


def control_comparisons(comparisons):
    rows = []
    main = comparisons[comparisons.run == "main"].set_index(["record_id", "tau"])
    for _, control in comparisons[comparisons.run != "main"].iterrows():
        key = (control.record_id, control.tau)
        if key not in main.index:
            continue
        baseline = main.loc[key]
        row = {"record_id": control.record_id, "tau": control.tau, "control_run": control.run}
        for column in ["J_N", "J_Sigma", "J_ratio", "J_ratio_lo", "J_ratio_hi", "mse_ratio",
                       "variance_ratio", "variance_reduction", "N_bias", "Sigma_bias", "N_slope", "Sigma_slope",
                       "N_variance", "Sigma_variance", "N_mse", "Sigma_mse", "empty_fraction",
                       "both_responses_identified", "both_calibrated_10percent", "bootstrap_reliable"]:
            row[f"main_{column}"] = baseline[column]
            row[f"control_{column}"] = control[column]
        row.update({
            "gain_ratio_control_over_main": safe_ratio(control.J_ratio, baseline.J_ratio),
            "gain_relative_change": safe_ratio(control.J_ratio, baseline.J_ratio) - 1,
            "N_J_relative_change": safe_ratio(control.J_N, baseline.J_N) - 1,
            "Sigma_J_relative_change": safe_ratio(control.J_Sigma, baseline.J_Sigma) - 1,
            "N_variance_relative_change": safe_ratio(control.N_variance, baseline.N_variance) - 1,
            "Sigma_variance_relative_change": safe_ratio(control.Sigma_variance, baseline.Sigma_variance) - 1,
            "N_mse_relative_change": safe_ratio(control.N_mse, baseline.N_mse) - 1,
            "Sigma_mse_relative_change": safe_ratio(control.Sigma_mse, baseline.Sigma_mse) - 1,
            "both_main_and_control_responses_identified": as_bool(baseline.both_responses_identified) and as_bool(control.both_responses_identified),
            "both_main_and_control_calibrated_10percent": as_bool(baseline.both_calibrated_10percent) and as_bool(control.both_calibrated_10percent),
            "main_gain_ci_lo_gt1": baseline.J_ratio_lo > 1,
            "control_gain_ci_lo_gt1": control.J_ratio_lo > 1,
            "complete_five_folds": True,
        })
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=CONTROL_BASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs", nargs="+", default=RUNS)
    parser.add_argument("--require-complete-main", action="store_true")
    args = parser.parse_args()
    root = args.project.resolve()
    out = root / "results/summary"
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((root / "protocol.json").read_text())
    durations = [float(x) for x in protocol["durations"]]
    metadata = pd.read_csv(root / "audit/metadata.csv")
    figure_key = pd.read_csv(root / "audit/quality_figure_record_key.csv")
    figure_key["figure_order"] = np.arange(len(figure_key))
    metadata = metadata.merge(figure_key[["record_id", "figure_label", "figure_order"]], on="record_id", validate="one_to_one")
    metadata = metadata.sort_values("figure_order")
    warnings, metric_frames, comparison_frames, fold_frames, status_rows = [], [], [], [], []
    for run in args.runs:
        for record_id in metadata.record_id:
            m, c, f, status = load_complete_run(root, run, record_id, durations, protocol, warnings)
            metric_frames.extend(m)
            comparison_frames.extend(c)
            fold_frames.extend(f)
            status_rows.append(status)
    metrics = attach_meta(concat(metric_frames, METRIC_BASE), metadata)
    comparisons = attach_meta(concat(comparison_frames, COMPARISON_BASE), metadata)
    folds = attach_meta(concat(fold_frames, FOLD_BASE), metadata)
    status = attach_meta(pd.DataFrame(status_rows), metadata)
    genotype = genotype_summary(comparisons)
    fold_pairs = attach_meta(fold_comparisons(folds), metadata)
    decomposition = attach_meta(variance_decomposition(root, metrics, warnings), metadata)
    pooled_folds = attach_meta(pooled_fold_comparison(comparisons, fold_pairs, decomposition), metadata)
    controls = attach_meta(control_comparisons(comparisons), metadata)
    records16 = comparisons[(comparisons.run == "main") & np.isclose(comparisons.tau.astype(float), 16)].copy()
    if not pooled_folds.empty:
        add = pooled_folds[(pooled_folds.run == "main") & np.isclose(pooled_folds.tau, 16)]
        extra = [c for c in add if c not in records16.columns and c not in ["run", "tau"]]
        records16 = records16.merge(add[["record_id"] + [c for c in extra if c != "record_id"]],
                                    on="record_id", how="left", validate="one_to_one")
    controls16 = controls[np.isclose(controls.tau.astype(float), 16)].copy()
    tables = {
        "all_metrics.csv": metrics, "all_comparisons.csv": comparisons, "all_fold_metrics.csv": folds,
        "run_status.csv": status, "genotype_tau_summary.csv": genotype,
        "records16s.csv": records16, "all_fold_comparisons.csv": fold_pairs,
        "variance_decomposition.csv": decomposition, "pooled_fold_gain_comparison.csv": pooled_folds,
        "control_comparisons_alltaus.csv": controls, "control_comparisons16s.csv": controls16,
    }
    for name, table in tables.items():
        atomic_csv(out / name, table)
    availability = {}
    for run, group in status.groupby("run", sort=True):
        availability[run] = {"expected_records": len(metadata),
                             "complete_records": int(group.record_complete.map(as_bool).sum()),
                             "complete_record_tau_pairs": int(group.complete_taus.sum()),
                             "expected_record_tau_pairs": len(metadata) * len(durations),
                             "missing_or_partial_record_ids": group.loc[~group.record_complete.map(as_bool), "record_id"].tolist()}
    complete_main = availability.get("main", {}).get("complete_records", 0) == len(metadata)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "complete_main": complete_main, "expected_main_records": len(metadata), "durations": durations,
        "availability": availability, "warnings": list(dict.fromkeys(warnings)),
        "definitions": {
            "eligibility": "Both N and Sigma metrics.n_folds must equal 5; synchronized comparison and 0..4 fold metric rows required.",
            "J_ratio": "J_Sigma / J_N", "mse_ratio": "MSE_N / MSE_Sigma",
            "variance_ratio": "Var_N / Var_Sigma", "variance_reduction": "1 - Var_Sigma / Var_N",
            "genotype_statistics": "Median and IQR over recording files; not an animal-level estimator; no genotype bootstrap.",
            "within_variance": "sum_f (n_f/n) Var_population(prediction | fold=f), multiplied by n/(n-1) to match the pooled sample variance convention.",
            "between_variance": "sum_f (n_f/n) (fold_mean - pooled_mean)^2, multiplied by n/(n-1).",
            "drift_interpretation": "Between-fold differences include temporal changes and differences among the separately fitted fold clocks; decomposition alone does not identify biological drift.",
            "within_diagnostic_J_ratio": "Ratio after replacing each pooled variance by its within-fold variance component while holding pooled response fixed; diagnostic only, not a newly trained/deployable estimator.",
            "pooled_fold_comparison": "Each fold uses its held-out temporal block and its own training-fitted clock; pooled scores are not arithmetic averages of fold scores.",
        },
        "genotype_tau_summary": to_records(genotype), "main_records_16s": to_records(records16),
        "controls_16s": to_records(controls16),
        "variance_decomposition_16s": to_records(decomposition[np.isclose(decomposition.tau.astype(float), 16)]),
        "table_rows": {name: len(table) for name, table in tables.items()},
    }
    atomic_json(out / "summary.json", summary)
    print(json.dumps({"complete_main": complete_main, "availability": {
        run: {k: v for k, v in value.items() if k != "missing_or_partial_record_ids"}
        for run, value in availability.items()}, "warning_count": len(summary["warnings"]),
        "output": str(out)}, ensure_ascii=False))
    if args.require_complete_main and not complete_main:
        raise SystemExit("Main analysis is still incomplete; partial status was written.")


if __name__ == "__main__":
    main()
