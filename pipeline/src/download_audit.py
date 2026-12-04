#!/usr/bin/env python3
"""Download, verify, and audit the complete public Stafford2009 subset.

No clock estimator is fitted here.  Event times retain the source's 20 kHz
resolution.  The usable interval follows the author's reader convention
(first to last observed spike); these are NOT claimed acquisition boundaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone

try:
    import h5py
    import numpy as np
except ModuleNotFoundError:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] /
                           "research_dataset_candidates/python_dependencies"))
    import h5py
    import numpy as np


COMMIT = "a1be18b93979fa2861c8e206472b57500bb7fb92"
REPOSITORY = "https://github.com/sje30/waverepo.git"
SOURCE_DIR = "hdf5/Stafford2009"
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


def dump_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def run_git(repository, *args):
    return subprocess.check_output(["git", "-C", str(repository), *args], text=True).strip()


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def get_source(project):
    repository = project / "source_repository"
    if not repository.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        REPOSITORY, str(repository)], check=True)
    if run_git(repository, "rev-parse", "HEAD") != COMMIT:
        subprocess.run(["git", "-C", str(repository), "fetch", "--depth", "1", "origin", COMMIT], check=True)
        subprocess.run(["git", "-C", str(repository), "checkout", "--detach", COMMIT], check=True)
    subprocess.run(["git", "-C", str(repository), "sparse-checkout", "set", SOURCE_DIR, "paper"], check=True)
    entries = []
    for line in run_git(repository, "ls-tree", "-r", "-l", "HEAD", "--", SOURCE_DIR).splitlines():
        meta, path = line.split("\t", 1)
        mode, kind, blob, size = meta.split()
        if path.endswith(".h5"):
            entries.append({"path": path, "git_blob_sha1": blob, "size_bytes": int(size)})
    assert len(entries) == 29, f"Expected 29 source HDF5 files, found {len(entries)}"
    return repository, entries


def verify_copy(repository, project, entries):
    manifest = []
    for entry in entries:
        source = repository / entry["path"]
        dest = project / "raw" / source.name
        if not dest.exists() or dest.stat().st_size != entry["size_bytes"]:
            shutil.copy2(source, dest)
        data = dest.read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        assert blob == entry["git_blob_sha1"], dest
        assert len(data) == entry["size_bytes"], dest
        manifest.append({**entry, "filename": dest.name, "sha256": sha256,
                         "git_blob_verified": True, "repository_commit": COMMIT,
                         "download_url": f"https://raw.githubusercontent.com/sje30/waverepo/{COMMIT}/{entry['path']}"})
    dump_json(project / "audit" / "download_manifest.json", {
        "repository": REPOSITORY, "commit": COMMIT,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "method": "shallow sparse git checkout; public API was rate limited",
        "files": manifest,
    })
    return manifest


def extract_source_notes(repository, project):
    dest = project / "audit" / "source_readers"
    dest.mkdir(exist_ok=True)
    with tarfile.open(repository / "paper/sjemea_0.40.tar.gz") as archive:
        for name in ["sjemea/R/hdf5_reader.R", "sjemea/R/litke.R"]:
            text = archive.extractfile(name).read()
            (dest / pathlib.Path(name).name).write_bytes(text)
    (dest / "README.txt").write_text(
        "Verbatim source reader files extracted from the authors' bundled sjemea_0.40.tar.gz.\n"
        f"Source repository: {REPOSITORY}\nCommit: {COMMIT}\n"
        "Original path: paper/sjemea_0.40.tar.gz\n"
        "Repository license: GPL-2.0 (see source_repository/LICENSE).\n\n" + BOUNDARY_NOTE + "\n"
        "litke.keep.spikes divides integer sample indexes by 20000.\n"
    )
    dump_json(project / "audit" / "sources.json", {
        "experimental_paper": {
            "title": "Spatial-Temporal Patterns of Retinal Waves Underlying Activity-Dependent Refinement of Retinofugal Projections",
            "authors": "Stafford BK, Sher A, Litke AM, Feldheim DA",
            "journal": "Neuron 64, 200-212 (2009)",
            "doi": "10.1016/j.neuron.2009.09.021",
            "full_text": "https://pmc.ncbi.nlm.nih.gov/articles/PMC2771121/",
            "method_summary": "512 electrodes; 20 kHz voltage sampling; Gaussian mixture clustering of waveform principal components from the seed and six neighboring electrodes; candidates without an autocorrelation refractory period were excluded.",
        },
        "repository_paper": {
            "title": "A data repository and analysis framework for spontaneous neural activity recordings in developing retina",
            "authors": "Eglen SJ, Weeks M, Jessop M, Simonotto J, Jackson T, Sernagor E",
            "journal": "GigaScience 3, 3 (2014)",
            "doi": "10.1186/2047-217X-3-3", "data_doi": "10.5524/100089",
            "full_text": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4076503/",
        },
        "source_repository": REPOSITORY, "source_commit": COMMIT,
    })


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


def quantiles(x):
    if len(x) == 0:
        return None
    return {str(q): float(np.quantile(x, q)) for q in [0, .01, .1, .25, .5, .75, .9, .99, 1]}


def audit_record(project, row):
    data = read_record(project / "raw" / row["filename"])
    all_isis = []
    units = []
    absolute_hashes, relative_hashes = {}, {}
    duplicate_units = []
    for k, (name, spikes) in enumerate(zip(data["names"], data["trains"])):
        isi = np.diff(spikes)
        all_isis.append(isi)
        digest = hashlib.sha256(spikes.astype("<i8").tobytes()).hexdigest()
        relative = hashlib.sha256((spikes - spikes[0]).astype("<i8").tobytes()).hexdigest()
        if digest in absolute_hashes:
            duplicate_units.append([absolute_hashes[digest], str(name)])
        absolute_hashes[digest] = str(name)
        relative_hashes[relative] = str(name)
        units.append({
            "record_id": row["record_id"], "unit_label": k, "unit_name": str(name),
            "x_um": float(data["positions"][k, 0]), "y_um": float(data["positions"][k, 1]),
            "spikes": len(spikes), "rate_Hz": len(spikes) / row["duration"],
            "min_isi_ms": float(isi.min() / 20) if len(isi) else None,
            "median_isi_ms": float(np.median(isi) / 20) if len(isi) else None,
            "isi_CV": float(isi.std() / isi.mean()) if len(isi) and isi.mean() > 0 else None,
            "fraction_isi_lt_0p5ms": float(np.mean(isi < 10)) if len(isi) else None,
            "fraction_isi_lt_1ms": float(np.mean(isi < 20)) if len(isi) else None,
            "fraction_isi_lt_2ms": float(np.mean(isi < 40)) if len(isi) else None,
            "fraction_isi_lt_3ms": float(np.mean(isi < 60)) if len(isi) else None,
            "zero_isis": int(np.sum(isi == 0)),
            "absolute_train_sha256": digest, "relative_train_sha256": relative,
        })
    isis = np.concatenate(all_isis)
    frames = np.sort(data["frames"])
    unique_frames, tie_counts = np.unique(frames, return_counts=True)
    ties = tie_counts > 1
    shifted = (frames - frames[0]) / FS
    rate_windows = {}
    for width in [1, 10, 30, 60, 120]:
        nbin = int(row["duration"] // width)
        edges = np.arange(nbin + 1) * width
        cs = np.histogram(shifted, bins=edges)[0]
        rates = cs / width
        q = np.array_split(rates, 4)
        quarter = [float(x.mean()) for x in q]
        rate_windows[str(width)] = {
            "bin_width_s": width, "complete_bins": len(rates), "rate_quantiles_Hz": quantiles(rates),
            "zero_bin_fraction": float(np.mean(cs == 0)),
            "count_Fano": float(cs.var() / cs.mean()) if cs.mean() else None,
            "quarter_mean_rates_Hz": quarter,
            "last_first_quarter_rate_ratio": quarter[-1] / quarter[0] if quarter[0] else None,
        }
    # Counts per unit in 5 equal temporal blocks, without imposing any stationarity claim.
    five = np.zeros((5, len(units)), dtype=np.int64)
    boundaries = np.linspace(frames[0], frames[-1] + 1, 6)
    for k, train in enumerate(data["trains"]):
        five[:, k] = np.histogram(train, boundaries)[0]
    five_totals = five.sum(axis=1)
    fractions = five / np.maximum(five_totals[:, None], 1)
    js = []
    for a, b in zip(fractions[:-1], fractions[1:]):
        m = (a + b) / 2
        valid_a, valid_b = a > 0, b > 0
        js.append(float((np.sum(a[valid_a] * np.log(a[valid_a] / m[valid_a])) +
                         np.sum(b[valid_b] * np.log(b[valid_b] / m[valid_b]))) / 2))
    info = {
        **row, "hdf5_keys": data["hdf5_keys"], "hdf5_meta": data["meta"],
        "summary_duration_equals_ceil_spike_span": bool(data["summary_duration"] == np.ceil(row["duration"])),
        "rounded_summary_rate_max_difference_Hz": float(np.max(np.abs(data["summary_rates"] - data["counts"] / row["duration"]))),
        "same_unit_isi_ms_quantiles": quantiles(isis / 20),
        "same_unit_isi_lt_0p5ms_fraction": float(np.mean(isis < 10)),
        "same_unit_isi_lt_1ms_fraction": float(np.mean(isis < 20)),
        "same_unit_isi_lt_2ms_fraction": float(np.mean(isis < 40)),
        "same_unit_isi_lt_3ms_fraction": float(np.mean(isis < 60)),
        "zero_same_unit_isis": int(np.sum(isis == 0)), "duplicate_complete_unit_trains": duplicate_units,
        "tied_sample_groups": int(np.sum(ties)), "events_in_tied_samples": int(np.sum(tie_counts[ties])),
        "events_in_tied_samples_fraction": float(np.sum(tie_counts[ties]) / len(frames)),
        "max_events_in_one_sample": int(tie_counts.max()),
        "rates_by_window": rate_windows,
        "five_temporal_block_spikes": five_totals.tolist(),
        "five_temporal_block_rates_Hz": (five_totals / (row["duration"] / 5)).tolist(),
        "adjacent_temporal_blocks_unit_fraction_JS_divergence_nats": js,
    }
    dump_json(project / "audit" / "records" / f"{row['record_id']}.json", info)
    return info, units


def overlap_audit(project, rows):
    """Screen same-date/genotype recordings using common names AND electrode sites.

    Shared names or positions alone are not evidence for repeated neurons.
    We compare exact integer sample times only where source clocks overlap.
    """
    pairs = []
    for a, b in itertools.combinations(rows, 2):
        if a["genotype_date_group"] != b["genotype_date_group"]:
            continue
        da = read_record(project / "raw" / a["filename"])
        db = read_record(project / "raw" / b["filename"])
        ia = {(str(name), *pos.tolist()): k for k, (name, pos) in enumerate(zip(da["names"], da["positions"]))}
        ib = {(str(name), *pos.tolist()): k for k, (name, pos) in enumerate(zip(db["names"], db["positions"]))}
        keys = ia.keys() & ib.keys()
        matches = []
        total_coincident = 0
        for key in keys:
            sa, sb = da["trains"][ia[key]], db["trains"][ib[key]]
            shared = len(np.intersect1d(sa, sb, assume_unique=False))
            total_coincident += shared
            if shared >= 10:
                matches.append({"unit_name": key[0], "position": list(key[1:]), "exact_shared_spikes": shared,
                                "fraction_of_smaller_train": shared / min(len(sa), len(sb))})
        pairs.append({"record_a": a["record_id"], "record_b": b["record_id"],
                      "same_date_genotype": a["genotype_date_group"],
                      "source_clock_overlap_s": max(0, min(a["record_stop"], b["record_stop"]) - max(a["record_start"], b["record_start"])),
                      "common_unit_name_and_position": len(keys), "exact_coincident_spikes": total_coincident,
                      "unit_pairs_with_at_least_10_shared_events": matches,
                      "probable_duplicate_overlap": any(x["exact_shared_spikes"] >= 50 and
                                                        x["fraction_of_smaller_train"] > .2 for x in matches)})
    dump_json(project / "audit" / "same_date_overlap.json", pairs)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    for name in ["raw", "events", "audit", "audit/records"]:
        (project / name).mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        rows = json.loads((project / "audit" / "metadata.json").read_text())
        manifest = json.loads((project / "audit" / "download_manifest.json").read_text())["files"]
    else:
        repository, entries = get_source(project)
        manifest = verify_copy(repository, project, entries)
        extract_source_notes(repository, project)
        rows = [export_record(project, entry) for entry in manifest]
        write_csv(project / "audit" / "metadata.csv", rows)
        dump_json(project / "audit" / "metadata.json", rows)
        dump_json(project / "audit" / "event_schema.json", {
            "format": "NumPy NPZ, allow_pickle=False",
            "times": "float64 seconds since first observed spike; sorted globally",
            "frames": "int64 sample offsets since first observed spike; 20 kHz",
            "labels": "int32 compact unit labels, 0..m-1, mapped by unit_names",
            "positions": "float64 m x 2 electrode positions in micrometers (multiple sorted units can share a site)",
            "duration": "float64 last observed minus first observed spike time; usable interval, not acquisition exposure",
            "record_start": "source first observed timestamp in seconds",
            "record_stop": "source last observed timestamp in seconds",
            "summary_duration": "original HDF5 rounded duration, stored separately",
            "tie_order": "ascending compact label at identical sample; sensitivity analysis should address unresolved ordering",
            "metadata_json": "string containing record metadata", "boundary_note": BOUNDARY_NOTE,
            "original_times_recovery": "times + record_start (exact integer sample origins also stored)",
        })
        print("EVENT_EXPORT_COMPLETE", flush=True)
    if args.export_only:
        return
    records, all_units = [], []
    for row in rows:
        record, units = audit_record(project, row)
        records.append(record)
        all_units.extend(units)
        print("AUDITED", row["record_id"], flush=True)
    write_csv(project / "audit" / "units.csv", all_units)
    quality_rows = []
    for record in records:
        quality_rows.append({
            "record_id": record["record_id"], "genotype": record["genotype"],
            "region": record["region"], "date": record["date"],
            "genotype_date_group": record["genotype_date_group"],
            "units": record["units"], "spikes": record["spikes"], "duration": record["duration"],
            "total_rate_Hz": record["total_rate_Hz"], "max_unit_rate_Hz": record["max_unit_rate_Hz"],
            "same_unit_isi_lt_1ms_fraction": record["same_unit_isi_lt_1ms_fraction"],
            "same_unit_isi_lt_2ms_fraction": record["same_unit_isi_lt_2ms_fraction"],
            "events_in_tied_samples_fraction": record["events_in_tied_samples_fraction"],
            "five_block_rate_max_min_ratio": max(record["five_temporal_block_rates_Hz"]) / min(record["five_temporal_block_rates_Hz"]),
            "five_block_rates_Hz": json.dumps(record["five_temporal_block_rates_Hz"]),
            "adjacent_block_unit_fraction_JS_nats": json.dumps(record["adjacent_temporal_blocks_unit_fraction_JS_divergence_nats"]),
        })
    write_csv(project / "audit" / "quality_summary.csv", quality_rows)
    pairs = overlap_audit(project, rows)
    duplicates = []
    for a, b in itertools.combinations(manifest, 2):
        if a["sha256"] == b["sha256"]:
            duplicates.append([a["filename"], b["filename"]])
    exact_trains = {}
    relative_trains = {}
    repeated_train_hashes = []
    repeated_relative_hashes = []
    for unit in all_units:
        digest = unit["absolute_train_sha256"]
        if digest in exact_trains:
            repeated_train_hashes.append([exact_trains[digest], [unit["record_id"], unit["unit_name"]]])
        else:
            exact_trains[digest] = [unit["record_id"], unit["unit_name"]]
        relative = unit["relative_train_sha256"]
        if relative in relative_trains:
            repeated_relative_hashes.append([relative_trains[relative], [unit["record_id"], unit["unit_name"]]])
        else:
            relative_trains[relative] = [unit["record_id"], unit["unit_name"]]
    interval_count = sum(r["spikes"] - r["units"] for r in rows)
    summary = {
        "files": len(rows), "WT_files": sum(r["genotype"] == "WT" for r in rows),
        "Beta2KO_files": sum(r["genotype"] == "Beta2KO" for r in rows),
        "total_source_bytes": sum(x["size_bytes"] for x in manifest),
        "total_spikes": sum(r["spikes"] for r in rows), "summed_unit_recordings": sum(r["units"] for r in rows),
        "total_usable_seconds": sum(r["duration"] for r in rows),
        "unit_count_range": [min(r["units"] for r in rows), max(r["units"] for r in rows)],
        "duration_range_s": [min(r["duration"] for r in rows), max(r["duration"] for r in rows)],
        "date_genotype_groups": sorted(set(r["genotype_date_group"] for r in rows)),
        "all_git_blobs_verified": all(x["git_blob_verified"] for x in manifest),
        "duplicate_files": duplicates, "exact_duplicate_unit_trains": repeated_train_hashes,
        "duplicate_unit_trains_after_time_shift": repeated_relative_hashes,
        "probable_duplicate_overlap_pairs": [p for p in pairs if p["probable_duplicate_overlap"]],
        "weighted_same_unit_isi_lt_1ms_fraction": sum(r["same_unit_isi_lt_1ms_fraction"] * (r["spikes"] - r["units"]) for r in records) / interval_count,
        "weighted_same_unit_isi_lt_2ms_fraction": sum(r["same_unit_isi_lt_2ms_fraction"] * (r["spikes"] - r["units"]) for r in records) / interval_count,
        "zero_same_unit_isis": sum(r["zero_same_unit_isis"] for r in records),
        "weighted_events_in_tied_samples_fraction": sum(r["events_in_tied_samples"] for r in records) / sum(r["spikes"] for r in records),
        "boundary_note": BOUNDARY_NOTE,
        "replication_note": "29 recording files; animal/retina identifiers absent. Date/genotype grouping is conservative but is not proven animal identity.",
        "genotype_note": "WT/Beta2KO derived from filenames; HDF5 meta lacks genotype in this subset.",
        "stationarity_note": "Quarter and block summaries are diagnostics; no recording is declared stationary from these diagnostics alone.",
        "records": records,
    }
    dump_json(project / "audit" / "audit_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
