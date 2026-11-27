# Event Order as a Resource for Time Estimation in Experimental Non-Markovian Dynamics

The codes and data in this repository accompany the paper of the same title.

This work is supported by the U.S. National Science Foundation under Grant No. DMR-2145256 and the Alfred P. Sloan Foundation Matter-to-Life Theory Award under Grant No. G-2025-25194.

We construct stochastic clocks from experimental event records and examine how retaining event order improves timing precision without using event timestamps in the clock readouts.

## Repository structure

```text
PRE_experimental_data/
├── README.md
├── stafford2009_clock_analysis/
│   ├── raw/                  # Retinal recordings (HDF5)
│   ├── src/                  # Python analysis scripts
│   └── protocol.json         # Analysis parameters
├── neuronal_clock_analysis/
│   ├── raw/                  # Cultured network recordings (MAT)
│   │   ├── APV_recordings/
│   │   ├── BIC_recordings/
│   │   └── SPONT_recordings/
│   ├── src/                  # Python analysis scripts
│   ├── audit/                # Analysis of all recordings
│   └── interpretation/       # Recurrence and frequency-filter analyses
└── figures/
    ├── export_plot_data.py   # Export numerical data for plotting
    ├── data/                 # Numerical tables for TikZ
    ├── panels/               # Individual figure panels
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

- **Retinal activity:** 29 recordings from Stafford et al. (2009), available in the repository curated by Eglen et al. (2014). [Original paper](https://doi.org/10.1016/j.neuron.2009.09.021) | [Repository paper](https://doi.org/10.1186/2047-217X-3-3) | [Dataset](https://doi.org/10.5524/100089).
- **Cultured neuronal networks:** 22 recordings analyzed from the dataset of Lonardoni et al. [Original paper](https://doi.org/10.1371/journal.pcbi.1005672) | [Dataset](https://doi.org/10.5061/dryad.5k67r).

Please cite the original publications and datasets when reusing the recordings.

## Reproducing the analysis

The analysis uses Python on macOS or Linux. Install the dependencies:

```bash
python3 -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 h5py==3.16.0 threadpoolctl==3.6.0
```

From the repository root, run:

```bash
python3 stafford2009_clock_analysis/src/run_all.py
python3 neuronal_clock_analysis/src/run_all.py
python3 figures/export_plot_data.py
```

The analysis scripts generate intermediate files and numerical results locally. The last command exports the numerical tables used to plot Figs. 2 and 3.

## Figures

The plot data used in the manuscript are included in `figures/data/`, so the figures can be compiled directly without rerunning the analysis. With LuaLaTeX, TikZ, PGFPlots and the `standalone` package installed, run:

```bash
cd figures
lualatex fig1_observation.tex
lualatex fig2_retina.tex
lualatex fig3_cultures.tex
```
