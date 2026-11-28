#!/usr/bin/env python3
"""Four descriptive quality panels from audit outputs; no clock results used."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

try:
    import numpy as np
    import matplotlib
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                           "research_dataset_candidates/python_dependencies"))
    import numpy as np
    import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator


COLORS = {"WT": "#2864A0", "Beta2KO": "#D97728"}
LABELS = {"WT": "WT", "Beta2KO": r"$\beta_2$KO"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project.resolve()
    audit = json.loads((root / "audit/audit_summary.json").read_text())
    records = sorted(audit["records"], key=lambda r: (r["genotype"] != "WT", r["record_id"]))
    counts = {"WT": 0, "Beta2KO": 0}
    names = []
    keys = []
    for r in records:
        group = r["genotype"]
        counts[group] += 1
        code = ("W" if group == "WT" else "K") + f"{counts[group]:02d}"
        names.append(code)
        keys.append({"figure_label": code, "record_id": r["record_id"],
                     "genotype": group, "date": r["date"], "region": r["region"]})
    with (root / "audit/quality_figure_record_key.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(keys[0]))
        writer.writeheader()
        writer.writerows(keys)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.1))
    fig.subplots_adjust(left=.085, right=.98, bottom=.12, top=.855,
                        wspace=.24, hspace=.53)
    fig.suptitle("Data quality and temporal stability", x=.085, y=.978,
                 ha="left", fontsize=18, fontweight="semibold")
    fig.text(.085, .938,
             f"Stafford2009  |  {len(records)} recordings  |  "
             f"{audit['total_spikes'] / 1e6:.2f} million events  |  20 kHz sampling",
             fontsize=11, color="#4B5563")
    fig.legend([Line2D([], [], marker="o", ls="", color=COLORS[g], markersize=6)
                for g in ["WT", "Beta2KO"]],
               [f"{LABELS[g]} ({counts[g]} recordings)" for g in ["WT", "Beta2KO"]],
               ncol=2, loc="upper left", bbox_to_anchor=(.077, .916),
               borderaxespad=0, columnspacing=2.3)

    x = np.arange(len(records))
    group_colors = [COLORS[r["genotype"]] for r in records]

    def decorate_records(ax):
        ax.set_xlim(-.8, len(records) - .2)
        ax.set_xticks(x, names, rotation=90, fontsize=7.2)
        ax.axvline(counts["WT"] - .5, color="#CBD5E1", lw=.8)
        ax.tick_params(axis="x", length=2, pad=3)
        ax.set_xlabel("Recording", labelpad=6)
        ax.grid(axis="y", color="#E5E7EB", linewidth=.6, zorder=0)
        ax.set_axisbelow(True)

    ax = axes[0, 0]
    ax.set_title("a   Unit firing rates", loc="left", pad=11)
    for i, r in enumerate(records):
        c = COLORS[r["genotype"]]
        lo, hi = r["median_unit_rate_Hz"], r["max_unit_rate_Hz"]
        ax.plot([i, i], [lo, hi], lw=1.05, color=c, alpha=.6)
        ax.scatter(i, hi, s=22, color=c, zorder=3)
        ax.scatter(i, lo, s=23, facecolors="white", edgecolors=c, linewidths=1.05, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(.07, 6)
    ax.yaxis.set_major_locator(FixedLocator([.1, .2, .5, 1, 2, 5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_ylabel("Unit rate (Hz; logarithmic scale)")
    ax.legend([Line2D([], [], marker="o", ls="", color="#334155", markersize=5),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", color="#334155", markersize=5)],
              ["Maximum", "Median"], ncol=2, loc="upper left", fontsize=8,
              borderaxespad=.3, handletextpad=.4, columnspacing=1)
    decorate_records(ax)

    ax = axes[0, 1]
    ax.set_title("b   Short intervals within a unit", loc="left", pad=11)
    for i, r in enumerate(records):
        c = COLORS[r["genotype"]]
        low = 100 * r["same_unit_isi_lt_1ms_fraction"]
        high = 100 * r["same_unit_isi_lt_2ms_fraction"]
        ax.plot([i, i], [low, high], lw=.9, color=c, alpha=.55)
        ax.scatter(i, high, s=24, marker="o", color=c, zorder=3)
        ax.scatter(i, low, s=25, marker="v", facecolors="white", edgecolors=c,
                   linewidths=1.05, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(.0004, .7)
    ax.yaxis.set_major_locator(FixedLocator([.001, .01, .1]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_ylabel("Intervals below threshold (%)")
    ax.legend([Line2D([], [], marker="o", ls="", color="#334155", markersize=5),
               Line2D([], [], marker="v", ls="", markerfacecolor="white", color="#334155", markersize=5)],
              ["< 2 ms", "< 1 ms"], ncol=2, loc="upper left", fontsize=8,
              borderaxespad=.3, handletextpad=.4, columnspacing=1)
    decorate_records(ax)

    ax = axes[1, 0]
    ax.set_title("c   Population rate across the recording", loc="left", pad=11)
    blocks = np.arange(1, 6)
    grouped = {g: [] for g in COLORS}
    for r in records:
        rates = np.asarray(r["five_temporal_block_rates_Hz"])
        normalized = rates / r["total_rate_Hz"]
        grouped[r["genotype"]].append(normalized)
        ax.plot(blocks, normalized, color=COLORS[r["genotype"]], lw=.9,
                alpha=.26, marker="o", ms=2.2, zorder=2)
    ax.axhline(1, color="#64748B", lw=.9, ls=(0, (3, 3)), zorder=1)
    for g in ["WT", "Beta2KO"]:
        ax.plot(blocks, np.mean(grouped[g], axis=0), color=COLORS[g],
                lw=2.4, marker="o", ms=5, zorder=4)
    ax.set_xlim(.85, 5.15)
    ax.set_ylim(.37, 1.55)
    ax.set_xticks(blocks)
    ax.set_xlabel("Consecutive equal-duration block")
    ax.set_ylabel("Population rate / recording mean")
    ax.grid(axis="y", color="#E5E7EB", linewidth=.6, zorder=0)
    ax.text(.02, .97, "Thin lines: individual recordings\nThick lines: descriptive genotype means",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
            color="#475569", bbox=dict(facecolor="white", edgecolor="none", alpha=.83, pad=2.5))

    ax = axes[1, 1]
    ax.set_title("d   Events with unresolved within-sample order", loc="left", pad=11)
    values = 100 * np.array([r["events_in_tied_samples_fraction"] for r in records])
    ax.bar(x, values, width=.72, color=group_colors, alpha=.88, zorder=3)
    ax.set_ylim(0, 5.3)
    ax.set_ylabel("Events sharing a 50 μs sample (%)")
    decorate_records(ax)

    fig.text(.085, .043,
             "W01–W17: WT; K01–K12: β₂KO. Record IDs are mapped in quality_figure_record_key.csv.\n"
             "All panels describe the supplied event records; recording files are not established independent biological replicates.",
             fontsize=8.4, color="#475569", ha="left", va="bottom", linespacing=1.55)
    output = root / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "data_quality.png", dpi=180)
    fig.savefig(output / "data_quality.pdf")
    plt.close(fig)
    print(output / "data_quality.png")
    print(output / "data_quality.pdf")


if __name__ == "__main__":
    main()
