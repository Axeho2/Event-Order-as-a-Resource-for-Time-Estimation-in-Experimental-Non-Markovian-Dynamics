#!/usr/bin/env python3
"""Scientific figures from held-out Stafford2009 clock results; no fitting.

Reads results/summary/all_{metrics,comparisons,fold_metrics}.csv when present,
otherwise the corresponding per-record tables.  The recording order is the
fixed W01--W17/K01--K12 key used in the data-quality figure.  Complete estimates
from all five held-out folds are required; no record is selected by its result.

    python src/plot_results.py
    python src/plot_results.py --allow-partial  # visibly provisional layout only

Writes clock_comparison, clock_controls, and calibration as 300-dpi PNG plus
editable PDF/SVG.  Re-running after more control runs finish updates the figures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator


COLORS = {"WT": "#2864A0", "Beta2KO": "#D97728"}
GROUP_LABELS = {"WT": "WT", "Beta2KO": r"$\beta_2$KO"}
MODEL_COLORS = {"N": "#64748B", "Sigma": "#008578"}
MODEL_LABELS = {"N": r"$N$ clock", "Sigma": r"$\Sigma$ clock"}
RATIO_LABEL = r"Precision ratio $J_\Sigma/J_N$"
GRAY = "#64748B"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
        "legend.frameon": False, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def _table(root, summary_name, individual_name):
    summary = root / "results" / "summary" / summary_name
    if summary.exists():
        return pd.read_csv(summary)
    files = sorted((root / "results").glob(f"*/*/{individual_name}"))
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True) if files else pd.DataFrame()


def _with_key(table, key):
    if table.empty:
        return table.copy()
    unknown = set(table.record_id).difference(key.record_id)
    if unknown:
        raise ValueError(f"result records absent from the fixed catalogue: {sorted(unknown)}")
    key_columns = ["record_id", "figure_label", "genotype", "date", "region"]
    return table.drop(columns=[c for c in key_columns[1:] if c in table]).merge(
        key[key_columns], on="record_id", how="left", validate="many_to_one")


def load_results(root, allow_partial=False):
    key = pd.read_csv(root / "audit" / "quality_figure_record_key.csv")
    if key.record_id.duplicated().any() or key.figure_label.duplicated().any():
        raise ValueError("recording key contains duplicates")
    protocol = json.loads((root / "protocol.json").read_text())
    durations = np.asarray(protocol["durations"], dtype=float)
    metrics = _table(root, "all_metrics.csv", "metrics.csv")
    comparison = _table(root, "all_comparisons.csv", "comparison.csv")
    folds = _table(root, "all_fold_metrics.csv", "fold_metrics.csv")
    idcols = ["run", "record_id", "tau"]
    if not metrics.empty:
        support = metrics.pivot(index=idcols, columns="model", values="n_folds")
        if not {"N", "Sigma"}.issubset(support.columns):
            complete = pd.DataFrame(columns=idcols)
        else:
            complete = support.loc[(support.N == protocol["n_blocks"]) &
                                   (support.Sigma == protocol["n_blocks"])].reset_index()[idcols]
        metrics = metrics.merge(complete, on=idcols, how="inner", validate="many_to_one")
        comparison = (comparison.merge(complete, on=idcols, how="inner", validate="one_to_one")
                      if not comparison.empty else comparison)
        folds = (folds.merge(complete, on=idcols, how="inner", validate="many_to_one")
                 if not folds.empty else folds)
    metrics, comparison, folds = [_with_key(t, key) for t in (metrics, comparison, folds)]
    main = comparison.loc[comparison.run == "main"] if not comparison.empty else comparison
    available = set(zip(main.record_id, main.tau)) if not main.empty else set()
    expected = {(record_id, float(tau)) for record_id in key.record_id for tau in durations}
    missing = expected.difference(available)
    if missing and not allow_partial:
        sample = ", ".join(f"{r} @ {t:g} s" for r, t in sorted(missing)[:4])
        raise RuntimeError(f"{len(missing)}/{len(expected)} main recording-duration results lack "
                           f"complete five-fold estimates ({sample}). "
                           "Use --allow-partial only for a provisional layout preview.")
    full_records = sum(all((r, float(t)) in available for t in durations) for r in key.record_id)
    return {"root": root, "key": key, "durations": durations, "protocol": protocol,
            "metrics": metrics, "comparison": comparison, "folds": folds,
            "provisional": bool(missing), "full_records": full_records}


def _run(data, table, run="main", tau=None):
    values = data[table]
    if values.empty:
        return values.copy()
    values = values.loc[values.run == run]
    if tau is not None:
        values = values.loc[np.isclose(values.tau, tau)]
    return values.copy()


def _finite_positive(values):
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values) & (values > 0)]


def _positive_bounds(*arrays, padding=.12):
    positive = [_finite_positive(values) for values in arrays]
    positive = np.concatenate([np.array([1.0])] + positive)
    low, high = positive.min(), positive.max()
    if high / low < 1.25:
        low, high = low / 1.3, high * 1.3
    margin = max(np.log(high / low) * padding, .08)
    return low * np.exp(-margin), high * np.exp(margin)


def _log_axis(ax, axis):
    getattr(ax, f"set_{axis}scale")("log")
    obj = ax.xaxis if axis == "x" else ax.yaxis
    obj.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=8))
    obj.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
    obj.set_minor_formatter(plt.NullFormatter())


def _duration_axis(ax, durations):
    ax.set_xscale("log", base=2)
    ax.set_xticks(durations, [f"{tau:g}" for tau in durations])
    ax.set_xlim(durations.min() / 1.12, durations.max() * 1.12)
    ax.set_xlabel(r"Elapsed duration $\tau$ (s)")


def _reference(ax, value=1, direction="h"):
    getattr(ax, f"ax{direction}line")(value, color=GRAY, lw=.85, ls=(0, (4, 3)), zorder=1)


def _grid(ax, axis="y"):
    ax.grid(axis=axis, which="major", color="#E5E7EB", lw=.55, zorder=0)
    ax.set_axisbelow(True)


def _title(ax, letter, text):
    ax.set_title(f"{letter}   {text}", loc="left", pad=11)


def _pending(ax, text="Control results pending"):
    ax.text(.5, .5, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=10, color=GRAY)


def _header(fig, data, title, subtitle):
    fig.suptitle(title, x=.08, y=.98, ha="left", fontsize=17, fontweight="semibold")
    # Keep physical title/subtitle spacing stable for short and tall figures.
    fig.text(.08, .98 - .40 / fig.get_figheight(), subtitle, ha="left", va="top",
             fontsize=10, color="#475569")
    if data["provisional"]:
        fig.text(.985, .98,
                 f"PROVISIONAL: {data['full_records']}/{len(data['key'])} complete recordings",
                 ha="right", va="top", fontsize=9, color="#B45309", fontweight="bold")


def _save(fig, root, stem):
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        path = directory / f"{stem}.{extension}"
        fig.savefig(path, dpi=300 if extension == "png" else None)
        print(path)
    plt.close(fig)


def _group_legend():
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[g], markersize=5)
               for g in COLORS]
    return handles, [GROUP_LABELS[g] for g in COLORS]


def _median_band(ax, table, value, color, label=None):
    if table.empty:
        return
    grouped = table.groupby("tau", sort=True)[value]
    summary = grouped.quantile([.25, .5, .75]).unstack()
    x = summary.index.to_numpy(dtype=float)
    ax.fill_between(x, summary[.25].to_numpy(), summary[.75].to_numpy(),
                    color=color, alpha=.15, lw=0, zorder=2)
    ax.plot(x, summary[.5].to_numpy(), color=color, lw=2.3, marker="o", ms=4,
            zorder=4, label=label)


def _ratio_curves(ax, data, genotype, limits):
    table = _run(data, "comparison")
    table = table.loc[table.genotype == genotype] if not table.empty else table
    color = COLORS[genotype]
    if not table.empty:
        for record_id in data["key"].loc[data["key"].genotype == genotype, "record_id"]:
            record = table.loc[table.record_id == record_id].sort_values("tau")
            values = record.J_ratio.to_numpy()
            values = np.where(np.isfinite(values) & (values > 0), values, np.nan)
            ax.plot(record.tau, values, color=color, alpha=.25, lw=.8, marker="o", ms=2, zorder=2)
        valid = table.loc[np.isfinite(table.J_ratio) & (table.J_ratio > 0)]
        _median_band(ax, valid, "J_ratio", color)
    else:
        _pending(ax, "Complete main results pending")
    _duration_axis(ax, data["durations"])
    _log_axis(ax, "y")
    ax.set_ylim(*limits)
    _reference(ax)
    _grid(ax)
    ax.set_ylabel(RATIO_LABEL)
    ax.text(.025, .975, "Thin: recordings\nThick: median; band: IQR",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color="#475569", bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=2))


def _forest(ax, data, tau):
    table = _run(data, "comparison", tau=tau)
    table = table.set_index("record_id") if not table.empty else table
    key = data["key"]
    if not table.empty:
        limits = _positive_bounds(table.J_ratio, table.J_ratio_lo, table.J_ratio_hi, padding=.08)
    else:
        limits = (.5, 2)
    for y, row in enumerate(key.itertuples(index=False)):
        if table.empty or row.record_id not in table.index:
            ax.text(.985, y, "pending", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=7, color="#94A3B8")
            continue
        result = table.loc[row.record_id]
        estimate, low, high = result.J_ratio, result.J_ratio_lo, result.J_ratio_hi
        color = COLORS[row.genotype]
        if np.isfinite(low) and np.isfinite(high) and low > 0 and high > 0:
            ax.hlines(y, low, high, color=color, lw=.95, alpha=.8)
            ax.plot([low, high], [y, y], "|", color=color, ms=3, mew=.7)
        if np.isfinite(estimate) and estimate > 0:
            identified = bool(result.get("both_responses_identified", False))
            ax.plot(estimate, y, "o", ms=4.5, mew=.95, mec=color,
                    mfc=color if identified else "white", zorder=3)
        else:
            ax.text(.985, y, f"{estimate:g}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=7, color=color)
    _log_axis(ax, "x")
    ax.set_xlim(*limits)
    ax.set_ylim(len(key) - .35, -.65)
    ax.set_yticks(np.arange(len(key)), key.figure_label, fontsize=7.3)
    for label, genotype in zip(ax.get_yticklabels(), key.genotype):
        label.set_color(COLORS[genotype])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.axhline((key.genotype == "WT").sum() - .5, color="#CBD5E1", lw=.8)
    _reference(ax, direction="v")
    _grid(ax, "x")
    ax.set_xlabel(RATIO_LABEL + " (95% interval)")
    ax.set_ylabel("Recording")


def _paired_control(ax, data, tau, run="shuffle"):
    main = _run(data, "comparison", tau=tau)
    control = _run(data, "comparison", run=run, tau=tau)
    if main.empty:
        _pending(ax, "Complete main results pending")
        return
    left = main.set_index("record_id")
    right = control.set_index("record_id") if not control.empty else control
    matched = 0
    jitter = np.linspace(-.11, .11, len(data["key"]))
    for i, row in enumerate(data["key"].itertuples(index=False)):
        if row.record_id not in left.index:
            continue
        color = COLORS[row.genotype]
        first = left.loc[row.record_id, "J_ratio"]
        second = (right.loc[row.record_id, "J_ratio"]
                  if not right.empty and row.record_id in right.index else np.nan)
        if np.isfinite(first) and first > 0:
            ax.plot(jitter[i], first, "o", color=color, ms=4, alpha=.8, zorder=3)
        if np.isfinite(first) and np.isfinite(second) and min(first, second) > 0:
            matched += 1
            ax.plot([jitter[i], 1 + jitter[i]], [first, second], color=color,
                    lw=.8, alpha=.3, zorder=2)
            ax.plot(1 + jitter[i], second, "o", color=color, ms=4, alpha=.8, zorder=3)
    limits = _positive_bounds(main.J_ratio, control.J_ratio if not control.empty else [])
    _log_axis(ax, "y")
    ax.set_ylim(*limits)
    ax.set_xlim(-.35, 1.35)
    ax.set_xticks([0, 1], ["Original order", "Permuted order\n(refitted clock)"])
    ax.set_ylabel(RATIO_LABEL)
    _reference(ax)
    _grid(ax)
    ax.legend(*_group_legend(), loc="upper right")
    ax.text(.025, .025, f"{matched}/{len(data['key'])} complete recording pairs",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=GRAY)
    if control.empty:
        ax.text(1, np.sqrt(limits[0] * limits[1]), "Pending", ha="center", va="center", color=GRAY)


def plot_comparison(data):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 10.8), gridspec_kw={"height_ratios": [1, 1.65]})
    fig.subplots_adjust(left=.08, right=.98, bottom=.14, top=.885, wspace=.29, hspace=.38)
    _header(fig, data, "Elapsed-time information from counts and event order",
            "Stafford2009 | Five-fold held-out estimates | Every supplied recording")
    main = _run(data, "comparison")
    limits = _positive_bounds(main.J_ratio if not main.empty else [])
    for ax, letter, genotype in zip(axes[0], ("a", "b"), COLORS):
        n = int((data["key"].genotype == genotype).sum())
        _title(ax, letter, f"{GROUP_LABELS[genotype]}: {n} recordings")
        _ratio_curves(ax, data, genotype, limits)
    tau = float(data["durations"][-1])
    _title(axes[1, 0], "c", f"Every recording at {tau:g} s")
    _forest(axes[1, 0], data, tau)
    _title(axes[1, 1], "d", f"Order-permutation control at {tau:g} s")
    _paired_control(axes[1, 1], data, tau)
    fig.text(.08, .032,
             r"$J=\tau^2(\partial_\tau\langle\hat\tau\rangle)^2/\mathrm{Var}[\hat\tau]$. "
             "Bands describe variation across recording files; they are not confidence intervals.\n"
             "Forest intervals: fold-stratified 120 s block bootstrap. Filled points: both response intervals are positive; open points: otherwise.\n"
             "W01–W17 and K01–K12 follow the data-quality record key. Recording files are not established independent biological replicates.",
             ha="left", va="bottom", fontsize=8.1, color="#475569", linespacing=1.55)
    _save(fig, data["root"], "clock_comparison")


def _control_pairs(data, run, tau):
    main = _run(data, "comparison", tau=tau)
    control = _run(data, "comparison", run=run, tau=tau)
    if main.empty or control.empty:
        return pd.DataFrame()
    return main[["record_id", "J_ratio", "genotype"]].rename(columns={"J_ratio": "x"}).merge(
        control[["record_id", "J_ratio"]].rename(columns={"J_ratio": "y"}), on="record_id",
        validate="one_to_one")


def _fold_summary(data, tau):
    folds = _run(data, "folds", tau=tau)
    main = _run(data, "comparison", tau=tau)
    if folds.empty or main.empty:
        return pd.DataFrame()
    pair = folds.pivot(index=["record_id", "fold"], columns="model", values="J")
    pair["fold_ratio"] = pair.Sigma / pair.N
    by_record = pair.groupby(level="record_id").fold_ratio.median().rename("y").reset_index()
    return main[["record_id", "J_ratio", "genotype"]].rename(columns={"J_ratio": "x"}).merge(
        by_record, on="record_id", validate="one_to_one")


def _scatter_identity(ax, table, xlabel, ylabel):
    if table.empty:
        _pending(ax)
        limits = (.5, 2)
    else:
        limits = _positive_bounds(table.x, table.y)
        for genotype in COLORS:
            group = table.loc[table.genotype == genotype]
            valid = np.isfinite(group.x) & np.isfinite(group.y) & (group.x > 0) & (group.y > 0)
            ax.scatter(group.loc[valid, "x"], group.loc[valid, "y"], color=COLORS[genotype],
                       s=25, alpha=.85, edgecolors="white", linewidths=.35, zorder=3)
        ax.text(.03, .97, f"{len(table)} matched recordings", transform=ax.transAxes,
                va="top", fontsize=8, color=GRAY)
    ax.plot(limits, limits, color=GRAY, lw=.9, ls=(0, (4, 3)), zorder=1)
    _reference(ax)
    _reference(ax, direction="v")
    _log_axis(ax, "x")
    _log_axis(ax, "y")
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _grid(ax, "both")


def plot_controls(data):
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 5.2))
    fig.subplots_adjust(left=.065, right=.985, bottom=.23, top=.79, wspace=.36)
    tau = float(data["durations"][-1])
    _header(fig, data, "Sensitivity and pooling controls",
            f"Stafford2009 | All available complete five-fold comparisons at {tau:g} s")
    _title(axes[0], "a", "Response-step size")
    _scatter_identity(axes[0], _control_pairs(data, "delta0.1", tau),
                      r"$J_\Sigma/J_N$, $\delta=0.2$", r"$J_\Sigma/J_N$, $\delta=0.1$")
    _title(axes[1], "b", "Unresolved within-sample order")
    _scatter_identity(axes[1], _control_pairs(data, "ties", tau),
                      r"$J_\Sigma/J_N$, original tie order", r"$J_\Sigma/J_N$, alternative tie order")
    _title(axes[2], "c", "Pooling held-out folds")
    _scatter_identity(axes[2], _fold_summary(data, tau),
                      r"Pooled $J_\Sigma/J_N$", r"Median within-fold $J_\Sigma/J_N$")
    fig.legend(*_group_legend(), loc="lower left", bbox_to_anchor=(.065, .115), ncol=2,
               borderaxespad=0)
    fig.text(.065, .035,
             "Diagonal: equality. Response-step and tie-order controls reuse the original held-out estimators.\n"
             "The fold comparison describes pooling sensitivity; it does not treat folds or recordings as independent biological replicates.",
             fontsize=8.3, color="#475569", ha="left", va="bottom", linespacing=1.5)
    _save(fig, data["root"], "clock_controls")


def _model_legend():
    return ([Line2D([], [], color=MODEL_COLORS[m], lw=2, marker="o", ms=4) for m in MODEL_COLORS],
            [MODEL_LABELS[m] for m in MODEL_COLORS])


def _mean_curves(ax, data, genotype, ylimits, signed):
    table = _run(data, "metrics")
    table = table.loc[table.genotype == genotype] if not table.empty else table
    for model, color in MODEL_COLORS.items():
        subset = table.loc[table.model == model] if not table.empty else table
        if subset.empty:
            continue
        for record_id in data["key"].loc[data["key"].genotype == genotype, "record_id"]:
            record = subset.loc[subset.record_id == record_id].sort_values("tau")
            ax.plot(record.tau, record.mean_prediction, color=color, lw=.75, alpha=.2, zorder=2)
        _median_band(ax, subset, "mean_prediction", color, MODEL_LABELS[model])
    durations = data["durations"]
    ax.plot(durations, durations, color="#0F172A", lw=1, ls=(0, (4, 3)), zorder=1)
    _duration_axis(ax, durations)
    if signed:
        ax.set_yscale("symlog", linthresh=float(durations.min()))
    else:
        _log_axis(ax, "y")
    ax.set_ylim(*ylimits)
    ax.set_ylabel(r"Mean held-out estimate $\langle\hat\tau\rangle$ (s)")
    _grid(ax)
    if table.empty:
        _pending(ax, "Complete main results pending")
    ax.legend(*_model_legend(), loc="upper left", ncol=2)


def _record_axis(ax, key):
    x = np.arange(len(key))
    ax.set_xlim(-.8, len(key) - .2)
    ax.set_xticks(x, key.figure_label, rotation=90, fontsize=7)
    for label, genotype in zip(ax.get_xticklabels(), key.genotype):
        label.set_color(COLORS[genotype])
    ax.tick_params(axis="x", length=2, pad=3)
    ax.axvline((key.genotype == "WT").sum() - .5, color="#CBD5E1", lw=.8)
    ax.set_xlabel("Recording")
    _grid(ax)


def _record_pairs(ax, data, table, value, factor=1):
    key = data["key"]
    indexed = table.set_index(["record_id", "model"]) if not table.empty else table
    for x, row in enumerate(key.itertuples(index=False)):
        coordinates = []
        for offset, model in zip((-.12, .12), MODEL_COLORS):
            if indexed.empty or (row.record_id, model) not in indexed.index:
                continue
            y = float(indexed.loc[(row.record_id, model), value]) * factor
            if not np.isfinite(y):
                continue
            ax.plot(x + offset, y, "o", ms=3.5, color=MODEL_COLORS[model],
                    mfc="white" if model == "N" else MODEL_COLORS[model], mew=.9, zorder=3)
            coordinates.append((x + offset, y))
        if len(coordinates) == 2:
            ax.plot(*np.array(coordinates).T, color="#94A3B8", lw=.65, alpha=.7, zorder=2)
    _record_axis(ax, key)


def _variance_decomposition(data, tau):
    folds = _run(data, "folds", tau=tau)
    rows = []
    if folds.empty:
        return pd.DataFrame()
    for (record_id, model), group in folds.groupby(["record_id", "model"]):
        n = group.n_test.to_numpy(dtype=float)
        means = group.mean_prediction.to_numpy(dtype=float)
        variances = group.variance.to_numpy(dtype=float)
        mean = np.dot(n, means) / n.sum()
        within_ss = np.dot(n - 1, variances)
        between_ss = np.dot(n, (means - mean)**2)
        total_ss = within_ss + between_ss
        rows.append({"record_id": record_id, "model": model,
                     "between_fraction": between_ss / total_ss if total_ss > 0 else np.nan})
    return pd.DataFrame(rows)


def plot_calibration(data):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.9))
    fig.subplots_adjust(left=.08, right=.98, bottom=.14, top=.865, wspace=.28, hspace=.43)
    _header(fig, data, "Held-out calibration and sources of estimator variance",
            "Stafford2009 | Same calibrated estimator across all durations within each fold")
    metrics = _run(data, "metrics")
    values = metrics.mean_prediction.to_numpy() if not metrics.empty else np.array([])
    finite = values[np.isfinite(values)]
    signed = bool(np.any(finite <= 0))
    if signed:
        low = min(0, finite.min())
        high = max(data["durations"].max(), finite.max())
        ylimits = (low - .12 * max(abs(low), .5), high * 1.15)
    else:
        ylimits = _positive_bounds(finite, data["durations"])
    for ax, letter, genotype in zip(axes[0], ("a", "b"), COLORS):
        _title(ax, letter, f"{GROUP_LABELS[genotype]}: mean estimate and true duration")
        _mean_curves(ax, data, genotype, ylimits, signed)
    tau = float(data["durations"][-1])
    _title(axes[1, 0], "c", f"Bias at {tau:g} s")
    _record_pairs(axes[1, 0], data, _run(data, "metrics", tau=tau), "relative_bias", 100)
    _reference(axes[1, 0], value=0)
    axes[1, 0].set_ylabel(r"Relative bias $(\langle\hat\tau\rangle/\tau-1)$ (%)")
    _title(axes[1, 1], "d", f"Between-fold means in pooled variance at {tau:g} s")
    _record_pairs(axes[1, 1], data, _variance_decomposition(data, tau), "between_fraction", 100)
    axes[1, 1].set_ylim(-1, 101)
    axes[1, 1].set_ylabel("Between-fold fraction of total variance (%)")
    fig.text(.08, .035,
             "Thin lines: individual recordings; thick lines: recording medians; bands: interquartile ranges. Dashed diagonal: unbiased estimation.\n"
             "Bottom panels: open gray points are N; filled green points are Σ. Between-fold fraction uses the exact sum-of-squares decomposition.\n"
             "All panels use held-out predictions. No test-set recalibration or clipping of negative estimates is applied.",
             fontsize=8.2, color="#475569", ha="left", va="bottom", linespacing=1.5)
    _save(fig, data["root"], "calibration")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    configure_style()
    data = load_results(args.project.resolve(), args.allow_partial)
    plot_comparison(data)
    plot_controls(data)
    plot_calibration(data)


if __name__ == "__main__":
    main()
