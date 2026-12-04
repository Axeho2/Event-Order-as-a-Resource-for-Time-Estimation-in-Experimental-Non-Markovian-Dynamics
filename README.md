# Event Order as a Resource for Time Estimation in Experimental Non-Markovian Dynamics

The codes and data in this repository accompany the paper of the same title [arXiv: [2611.41898](https://arxiv.org/abs/2611.41898)].

This work is supported by the U.S. National Science Foundation under Grant No. DMR-2145256 and the Alfred P. Sloan Foundation Matter-to-Life Theory Award under Grant No. G-2025-25194.

We construct stochastic clocks from experimental event records and examine how local recurrence in neuronal activity improves timing precision. This repository contains the original recordings, analysis codes, numerical results, fitted models, and plotting codes for Figs. 2 and 3.

## Repository structure

```text
PRE_experimental_data/
├── README.md
├── requirements.txt
├── analysis_protocol.json
├── cohort_manifest.csv
├── cohort_scope.json
├── recover_original.py
├── restore_results.py
├── pipeline/
│   ├── raw/                    # 29 original HDF5 recordings
│   ├── audit/                  # Data provenance and metadata
│   ├── protocol.json
│   ├── src/                    # Original count and sequence clock analysis
│   └── results/summary/        # Numerical results for Fig. 2
├── src/                        # Recurrence analysis and randomization controls
├── summary/                    # Numerical results for Fig. 3
├── saved_results/
│   ├── baseline_models.h5
│   ├── recurrence_models.h5
│   └── record_details.tar.xz
└── figures/
    ├── data/
    ├── panels/
    ├── export_retina_plot_data.py
    ├── export_recurrence_plot_data.py
    ├── preamble.tex
    ├── prl_style.tex
    ├── fig2_retina.tex
    ├── fig2_retina.pdf
    ├── fig3_recurrence.tex
    └── fig3_recurrence.pdf
```

## Experimental data

No new experiments were performed in this study. We use all 29 recordings of spontaneous retinal activity from Stafford et al. (2009), curated by Eglen et al. (2014), including 17 WT and 12 Beta2KO recordings.

[Original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC2771121/) | [Repository paper](https://doi.org/10.1186/2047-217X-3-3) | [Dataset](https://doi.org/10.5524/100089).

Please cite the original publications and dataset when reusing the recordings. The source repository and version are documented in `pipeline/audit/sources.json`.

## Numerical results

- **Fig. 2:** [Timing gains and precision](pipeline/results/summary/all_comparisons.csv), [genotype summaries](pipeline/results/summary/genotype_tau_summary.csv), and [variance decomposition](pipeline/results/summary/variance_decomposition.csv).
- **Fig. 3:** [All results](summary/all_record_results.csv), [genotype summaries](summary/cohort_summary.csv), and [fold-level results](summary/all_fold_metrics.csv). The full recurrence analysis contains 3,132 recording-model-duration combinations (29 recordings, 18 variants, six durations).
- **Calibration:** [All regularization parameter validation results](summary/all_rho_validation.csv) and [recurrence coefficients](summary/order_coefficients.csv).
- **Local structure:** [Physical recurrence intervals](summary/recurrence_physical_intervals.csv), [run statistics](summary/same_label_run_description.csv), and [randomization controls](summary/control_mixing_summary.csv).

The original fitted models are stored in `saved_results/` as two HDF5 files. Each model group under `/models` is named by its original relative path and contains its coefficients, intercept, feature definitions, and metadata. Identical arrays are shared within each HDF5 file. The archive `record_details.tar.xz` retains the detailed per-record numerical results, configuration files, validation trials, and solver diagnostics. Redundant fold-specific JSON files are reconstructed from the corresponding aggregate selection and diagnostics files. All saved model parameters and numerical results are retained without refitting.

Reproducible event arrays, feature caches, temporary files, and bulk per-window predictions are excluded. The estimates used for the histogram in Fig. 2(d) are retained in `figures/data/retina_example_estimates_8s.csv`.

## Reproducing the analysis

Install the Python dependencies (Python 3.12; Linux or macOS):

```bash
python3 -m pip install -r requirements.txt
```

The summary results and figures are directly accessible without restoring the detailed files. To restore the original per-record result and model directories, run:

```bash
python3 restore_results.py
```

To recompute the recurrence analysis using the saved original count and sequence clocks, start from a fresh copy of this compact repository and run:

```bash
python3 restore_results.py --baseline
python3 recover_original.py
python3 src/run_cohort.py --workers 1 --threads 2 --controls run_packets within16 --drop-cache
python3 src/summarize_cohort.py --require-complete
python3 src/summarize_coefficients.py
python3 src/describe_recurrence.py
```

The original analysis and controls can also be recomputed from the raw recordings in a fresh copy:

```bash
python3 pipeline/src/run_all.py --workers 1 --threads 2
```

## Figures

Regenerate the plotting tables from the included summary results:

```bash
python3 figures/export_retina_plot_data.py
python3 figures/export_recurrence_plot_data.py
```

Compile the figures with LuaLaTeX, TikZ, PGFPlots, and the `standalone` package:

```bash
cd figures
lualatex fig2_retina.tex
lualatex fig3_recurrence.tex
```
