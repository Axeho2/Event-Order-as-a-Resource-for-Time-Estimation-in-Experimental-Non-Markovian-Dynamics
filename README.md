# Event Order as a Resource for Time Estimation in Experimental Non-Markovian Dynamics

The codes and data in this repository accompany the paper of the same title [[J. Zheng, Z. Lu, *Phys. Rev. E*](DOI_URL), arXiv: [ARXIV_ID](ARXIV_URL)].

This work is supported by the U.S. National Science Foundation under Grant No. DMR-2145256 and the Alfred P. Sloan Foundation Matter-to-Life Theory Award under Grant No. G-2025-25194.

We construct stochastic clocks from experimental event records and examine how retaining event order improves timing precision. The repository contains the original recordings, analysis codes, fitted models, parameter selection results, numerical results, and plotting codes.

## Repository structure

```text
PRE_experimental_data/
├── README.md
├── stafford2009_clock_analysis/
│   ├── raw/                  # Original retinal recordings (HDF5)
│   ├── src/                  # Data processing, clock fitting, and plotting
│   ├── audit/                # Data sources, metadata, and recording checks
│   ├── models/               # Fitted clock coefficients
│   ├── results/              # Numerical results and control analyses
│   │   ├── main/
│   │   ├── shuffle/
│   │   ├── delta0.1/
│   │   ├── ties/
│   │   ├── cluster240/
│   │   └── summary/
│   ├── protocol.json
│   └── requirements.txt
├── neuronal_clock_analysis/
│   ├── raw/                  # Original cultured-network recordings (MAT)
│   │   ├── APV_recordings/
│   │   ├── BIC_recordings/
│   │   └── SPONT_recordings/
│   ├── src/                  # Data processing, clock fitting, and plotting
│   ├── audit/                # Recording survey and recurrence results
│   ├── interpretation/       # Clock decomposition and frequency-filter analysis
│   ├── models/               # Fitted clock coefficients
│   ├── results/              # Numerical results and control analyses
│   └── requirements.txt
└── figures/
    ├── export_plot_data.py   # Export numerical tables for Figs. 2 and 3
    ├── data/                 # Numerical tables used by PGFPlots
    ├── panels/               # Individual TikZ panels
    ├── preamble.tex
    ├── prl_style.tex
    ├── fig1_observation.tex
    ├── fig1_observation.pdf
    ├── fig2_retina.tex
    ├── fig2_retina.pdf
    ├── fig3_cultures.tex
    └── fig3_cultures.pdf
```

## Experimental data

The original experimental recordings were obtained from publicly available datasets. No new experiments were performed in this study.

- **Retinal activity:** 29 recordings from Stafford et al. (2009), curated by Eglen et al. (2014). [Original paper](https://doi.org/10.1016/j.neuron.2009.09.021) | [Repository paper](https://doi.org/10.1186/2047-217X-3-3) | [Dataset](https://doi.org/10.5524/100089).
- **Cultured neuronal networks:** 22 usable recordings from Lonardoni et al. The five excluded source files are also retained. [Original paper](https://doi.org/10.1371/journal.pcbi.1005672) | [Dataset](https://doi.org/10.5061/dryad.5k67r).

Please cite the original publications and datasets when reusing the recordings.

## Numerical results

The saved results include timing precision, timing gains, confidence intervals, individual-window predictions, regularization parameter selections, fitted coefficients, and control analyses. The main summary tables are:

- [Retinal recordings: all comparisons](stafford2009_clock_analysis/results/summary/all_comparisons.csv) and [genotype summaries](stafford2009_clock_analysis/results/summary/genotype_tau_summary.csv).
- [Cultured networks: all 22 recordings](neuronal_clock_analysis/results/all_record_comparison.csv) and [results at 1.6 s](neuronal_clock_analysis/results/all_records_at_1p6s.csv).

## Reproducing the analysis

The analysis uses Python 3.12. Install the dependencies from the repository root:

```bash
python3 -m pip install -r stafford2009_clock_analysis/requirements.txt
python3 -m pip install -r neuronal_clock_analysis/requirements.txt
```

The main analysis pipelines, including the control analyses, are run with:

```bash
python3 stafford2009_clock_analysis/src/run_all.py
python3 neuronal_clock_analysis/src/run_all.py
```

The scripts write results and fitted models to their respective project directories. The saved results are included, so rerunning the clock fitting is not required to reproduce the manuscript figures.

## Figures

The numerical tables used in the manuscript figures are included in `figures/data/`. To regenerate the tables from the saved analysis results, run:

```bash
python3 figures/export_plot_data.py
```

To compile the figures, use LuaLaTeX with TikZ, PGFPlots, and the `standalone` package:

```bash
cd figures
lualatex fig1_observation.tex
lualatex fig2_retina.tex
lualatex fig3_cultures.tex
```
