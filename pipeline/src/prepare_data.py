#!/usr/bin/env python3
"""Convert the included Stafford2009 HDF5 recordings into canonical event arrays.

The HDF5 reading and conversion functions below are retained from the original
analysis. Source: Stafford et al. (2009), doi:10.1016/j.neuron.2009.09.021;
Eglen et al. (2014), doi:10.1186/2047-217X-3-3; dataset doi:10.5524/100089.
HDF5 snapshot: https://github.com/sje30/waverepo/tree/a1be18b93979fa2861c8e206472b57500bb7fb92/hdf5/Stafford2009
Install: python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 h5py==3.16.0 threadpoolctl==3.6.0
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import re
import h5py
import numpy as np

FS = 20000
PATTERN = re.compile(r"Stafford2009_(WT|Beta2KO)_37C_(Dorsal|Nasal|Temporal|Ventral)_(\d{4}-\d{2}-\d{2})-(\d+)\.h5")
BOUNDARY_NOTE = (
    "The HDF5 files do not contain acquisition start/stop fields. The author's "
    "bundled sjemea/R/hdf5_reader.R construct.s and sjemea/R/litke.R default to "
    "the first and last observed spikes. We use that observable usable interval, "
    "not an independently known acquisition exposure. summary/duration is a "
    "rounded summary, equal to ceil(last_spike-first_spike) in all 29 files. "
    "Clock fitting must exclude boundary-adjacent windows."
)


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_record(path):
    with h5py.File(path, "r") as f:
        counts = f["sCount"][()].astype(np.int64)
        values = f["spikes"][()].astype(np.float64)
        positions = f["epos"][()].astype(np.float64)
        if positions.shape == (2, len(counts)):
            positions = positions.T
        names = f["names"][()].astype(str)
        summary_duration = float(f["summary/duration"][()].ravel()[0])
        summary_rates = f["summary/frate"][()].astype(float)
        meta = {k: [x.decode() if isinstance(x, bytes) else x.item() if hasattr(x, "item") else x
                    for x in f["meta"][k][()].ravel()] for k in f["meta"]}
        hdf5_keys = []
        f.visititems(lambda k, v: hdf5_keys.append(k) if isinstance(v, h5py.Dataset) else None)
    assert sum(counts) == len(values)
    assert positions.shape == (len(counts), 2)
    assert len(names) == len(counts)
    assert len(np.unique(names)) == len(names)
    assert np.all(np.isfinite(values))
    frames = np.rint(values * FS).astype(np.int64)
    sample_error = float(np.max(np.abs(values * FS - frames)))
    assert sample_error < 1e-5, (path, sample_error)
    edges = np.r_[0, np.cumsum(counts)]
    trains = [frames[edges[k]:edges[k + 1]] for k in range(len(counts))]
    assert all(np.all(np.diff(x) >= 0) for x in trains)
    return {
        "counts": counts, "values": values, "frames": frames, "trains": trains,
        "positions": positions, "names": names, "summary_duration": summary_duration,
        "summary_rates": summary_rates, "meta": meta, "hdf5_keys": hdf5_keys,
        "sample_grid_max_error_samples": sample_error,
    }


def export_record(project, manifest):
    path = project / "raw" / manifest["filename"]
    match = PATTERN.fullmatch(path.name)
    assert match, path.name
    genotype, region, date, session = match.groups()
    record_id = f"{genotype}_{region}_{date}-{session}"
    data = read_record(path)
    frames, counts = data["frames"], data["counts"]
    first, last = int(frames.min()), int(frames.max())
    start, stop = first / FS, last / FS
    duration = (last - first) / FS
    labels = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    # Tied events are preserved; canonical deterministic order is ascending label.
    order = np.lexsort((labels, frames))
    ordered_frames = frames[order] - first
    ordered_labels = labels[order]
    assert np.array_equal(np.bincount(ordered_labels, minlength=len(counts)), counts)
    assert np.all(np.diff(ordered_frames) >= 0)
    assert ordered_frames[0] == 0 and ordered_frames[-1] == last - first
    row = {
        "record_id": record_id, "filename": path.name, "genotype": genotype,
        "region": region, "date": date, "session_on_date": int(session),
        "genotype_date_group": f"{genotype}_{date}",
        "biological_replication_unit": "unknown; file is recording unit, not proven independent animal/retina",
        "temperature_C": 37, "age_postnatal_days": float(data["meta"]["age"][0]),
        "units": len(counts), "spikes": len(frames), "record_start": start,
        "record_stop": stop, "duration": duration,
        "summary_duration": data["summary_duration"], "sampling_frequency": FS,
        "sampling_resolution": 1 / FS,
        "sample_grid_max_error_samples": data["sample_grid_max_error_samples"],
        "total_rate_Hz": len(frames) / duration,
        "min_unit_rate_Hz": float(counts.min() / duration),
        "median_unit_rate_Hz": float(np.median(counts) / duration),
        "max_unit_rate_Hz": float(counts.max() / duration),
        "unique_positions": len(np.unique(data["positions"], axis=0)),
        "genotype_source": "filename; absent from HDF5 meta",
        "boundary_source": "author-reader observable spike-range convention; acquisition boundaries unknown",
        "sha256": manifest["sha256"], "git_blob_sha1": manifest["git_blob_sha1"],
    }
    # Plain-string scalars make loading safe with allow_pickle=False.
    target = project / "events" / f"{record_id}.npz"
    np.savez_compressed(
        target, times=ordered_frames.astype(np.float64) / FS,
        frames=ordered_frames, labels=ordered_labels,
        positions=data["positions"], unit_names=data["names"], unit_counts=counts,
        duration=np.float64(duration), record_start=np.float64(start), record_stop=np.float64(stop),
        original_first_frame=np.int64(first), summary_duration=np.float64(data["summary_duration"]),
        sampling_frequency=np.int64(FS), sampling_resolution=np.float64(1 / FS),
        metadata_json=np.array(json.dumps(row, ensure_ascii=False)),
        boundary_note=np.array(BOUNDARY_NOTE),
        tie_order=np.array("ascending compact label within a 50 microsecond sample; ties are preserved"),
    )
    print(json.dumps({"event_file": str(target), "units": row["units"], "spikes": row["spikes"],
                      "duration": duration}), flush=True)
    return row



def main():
    project = Path(__file__).resolve().parents[1]
    for name in ('events', 'audit', 'results', 'logs'):
        (project / name).mkdir(parents=True, exist_ok=True)
    files = sorted((project / 'raw').glob('*.h5'))
    assert len(files) == 29, 'Expected all 29 Stafford2009 recordings'
    rows = []
    for path in files:
        # Same provenance fields as the original export; no separate checksum file.
        data = path.read_bytes()
        manifest = {'filename': path.name,
                    'sha256': hashlib.sha256(data).hexdigest(),
                    'git_blob_sha1': hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()}
        rows.append(export_record(project, manifest))
    write_csv(project / 'audit' / 'metadata.csv', rows)
    ordered = sorted(rows, key=lambda row: (row['genotype'] != 'WT', row['record_id']))
    counts = {'WT': 0, 'Beta2KO': 0}
    key = []
    for row in ordered:
        group = row['genotype']
        counts[group] += 1
        key.append({'figure_label': ('W' if group == 'WT' else 'K') + f'{counts[group]:02d}',
                    **{name: row[name] for name in ('record_id', 'genotype', 'date', 'region')}})
    write_csv(project / 'audit' / 'quality_figure_record_key.csv', key)


if __name__ == '__main__':
    main()
