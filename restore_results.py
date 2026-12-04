#!/usr/bin/env python3
"""Restore saved final results to the paths expected by the original analysis scripts.

No fitting or data processing is performed. Existing files are not overwritten.
Usage: python restore_results.py [--baseline]
"""
from pathlib import Path
import argparse, json, re, tarfile
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / 'saved_results'


def read_array(dataset):
    dtype = np.dtype(dataset.attrs['numpy_dtype'])
    shape = tuple(dataset.attrs['numpy_shape'])
    if dataset.attrs['encoding'] == 'utf8-json':
        data = json.loads(dataset[()].tobytes().decode('utf-8'))
    else:
        data = dataset[()]
    return np.asarray(data, dtype=dtype).reshape(shape)


def restore_models(archive):
    with h5py.File(archive, 'r') as h:
        paths = []
        h['models'].visititems(lambda name, obj: paths.append(name) if isinstance(obj, h5py.Group) and name.endswith('.npz') else None)
        for name in paths:
            target = ROOT / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            model = h['models'][name]
            np.savez_compressed(target, **{k: read_array(model[k]) for k in model})
        return len(paths)


def restore_tables(baseline_only):
    with tarfile.open(SAVED / 'record_details.tar.xz', 'r:xz') as tar:
        reconstruct = []
        for m in tar:
            if not m.isfile():
                continue
            if m.name == 'reconstructed_fit_files.json':
                reconstruct = json.load(tar.extractfile(m))
                continue
            if baseline_only and not m.name.startswith('pipeline/results/'):
                continue
            target = (ROOT / m.name).resolve()
            if not target.is_relative_to(ROOT):
                raise ValueError(f'Invalid archive path: {m.name}')
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(m).read())
    for name in reconstruct:
        if baseline_only and not name.startswith('pipeline/results/'):
            continue
        target = ROOT / name
        if target.exists():
            continue
        match = re.fullmatch(r'fold(\d+)(?:_(N|Sigma))?_fit\.json', target.name)
        fold, model = int(match.group(1)), match.group(2) or 'Sigma'
        trials = json.loads(target.with_name('selection.json').read_text())
        diagnostics = json.loads(target.with_name('solver_diagnostics.json').read_text())
        trials = [t for t in trials if int(t['fold']) == fold and t.get('model', 'Sigma') == model]
        diag = [d for d in diagnostics if int(d['fold']) == fold and d.get('model', 'Sigma') == model]
        assert len(diag) == 1
        key = 'selection' if name.startswith('pipeline/') else 'trials'
        target.write_text(json.dumps({key: trials, 'diagnostics': diag[0]}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', action='store_true', help='Restore only the original count/sequence models and results.')
    args = p.parse_args()
    restore_tables(args.baseline)
    count = restore_models(SAVED / 'baseline_models.h5')
    if not args.baseline:
        count += restore_models(SAVED / 'recurrence_models.h5')
    print(f'Restored saved results and {count} available models (existing files left unchanged).')


if __name__ == '__main__':
    main()
