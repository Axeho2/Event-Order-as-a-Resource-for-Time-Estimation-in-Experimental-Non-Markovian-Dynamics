#!/usr/bin/env python3
"""Run all 22 original-record clock comparisons and the reported controls.

Data: Lonardoni et al. (2017), doi:10.1371/journal.pcbi.1005672;
Dryad dataset doi:10.5061/dryad.5k67r. The raw MAT files are unmodified.
The two BIC d1 files lack time calibration; SPONT d12-d14 duplicate portions
of d9-d11. These five source files are retained for the exclusion audit but are not fitted.
Install: python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 threadpoolctl==3.6.0
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, check=True)

if __name__ == '__main__':
    for condition in ('basal', 'BIC'):
        label = f'd2_{condition}_main'
        run('src/clock_analysis.py', '--record', f'BIC_recordings/d2_{condition}.mat', '--label', label)
        run('src/clock_controls.py', '--main-label', label, '--control', 'all')
    run('audit/run_screen.py')
    run('interpretation/channel_audit.py')
    run('interpretation/posthoc_clock_decomposition.py')
    for condition in ('basal', 'BIC'):
        run('interpretation/published_rate_filter/run_published_rate_filter.py', '--condition', condition)
