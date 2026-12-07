"""Spikepack Zarr 3 worker, run in .venv-spikepack."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
# Spikepack export and validation.
def load_alf_spikes(alf_probe_folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the two ALF arrays used by spikepack."""
    times_path = alf_probe_folder / "spikes.times.npy"
    clusters_path = alf_probe_folder / "spikes.clusters.npy"
    missing = [path.name for path in (times_path, clusters_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing ALF file(s) in {alf_probe_folder}: {', '.join(missing)}"
        )

    times = np.load(times_path, mmap_mode="r", allow_pickle=False)
    clusters = np.load(clusters_path, mmap_mode="r", allow_pickle=False)
    if times.ndim != 1 or clusters.ndim != 1:
        raise ValueError("spikes.times and spikes.clusters must be one-dimensional")
    if times.size != clusters.size:
        raise ValueError(
            "spikes.times and spikes.clusters have different lengths: "
            f"{times.size} != {clusters.size}"
        )
    if times.size and (not np.isfinite(times).all() or np.any(np.diff(times) < 0)):
        raise ValueError("spikes.times must contain finite values sorted in ascending order")
    if not np.issubdtype(clusters.dtype, np.integer):
        raise TypeError(f"spikes.clusters must have an integer dtype, got {clusters.dtype}")
    return times, clusters


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _file_hash(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _publish_store(local_store: Path, output: Path, overwrite: bool) -> None:
    """Copy a validated local Zarr store to its destination, then rename it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.copying-{uuid.uuid4().hex}")
    backup = output.with_name(f".{output.name}.backup-{uuid.uuid4().hex}")
    try:
        shutil.copytree(local_store, staging)
        for source in local_store.rglob("*"):
            if source.is_file():
                copied = staging / source.relative_to(local_store)
                if copied.stat().st_size != source.stat().st_size or _file_hash(copied) != _file_hash(source):
                    raise IOError(f"Spikepack copy verification failed: {copied}")
        if output.exists():
            if not overwrite:
                raise FileExistsError(f"Output already exists: {output}")
            os.replace(output, backup)
        try:
            os.replace(staging, output)
        except Exception:
            if backup.exists():
                os.replace(backup, output)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def select_good_spikes(
    times: np.ndarray,
    clusters: np.ndarray,
    bombcell_labels_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep spikes from Bombcell good and non-somatic-good units only."""
    if not bombcell_labels_path.is_file():
        raise FileNotFoundError(f"Bombcell labels not found: {bombcell_labels_path}")
    labels = pd.read_csv(bombcell_labels_path, index_col=0)
    if "bombcell_label" not in labels.columns:
        raise ValueError(
            f"Missing bombcell_label column in {bombcell_labels_path}"
        )
    good_rows = labels["bombcell_label"].isin(["good", "non_soma_good"])
    try:
        good_cluster_ids = labels.index[good_rows].to_numpy(dtype=clusters.dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bombcell cluster IDs must be integers") from exc
    if good_cluster_ids.size == 0:
        raise ValueError(f"No good units found in {bombcell_labels_path}")

    keep = np.isin(clusters, good_cluster_ids)
    selected_times = np.asarray(times[keep])
    selected_clusters = np.asarray(clusters[keep])
    present_good_ids = np.unique(selected_clusters)
    if present_good_ids.size == 0:
        raise ValueError("No ALF spikes belong to a Bombcell good unit")
    return selected_times, selected_clusters, present_good_ids


def compress_alf_spikes(
    alf_probe_folder: Path,
    output: Path,
    quantization_us: int = 100,
    chunk_size: int = 1_000_000,
    good_only: bool = False,
    bombcell_labels_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, int | float | str | bool]:
    """Create a spikepack Zarr store and verify its complete round trip."""
    if quantization_us <= 0:
        raise ValueError("quantization_us must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {output}")

    try:
        from importlib.metadata import version

        from spikepack import read_zarr, write_zarr
    except ImportError as exc:
        raise RuntimeError(
            "spikepack with Zarr support is not installed; run: "
            "python -m pip install --upgrade "
            "'spikepack[zarr] @ git+https://github.com/int-brain-lab/spikepack.git'"
        ) from exc
    zarr_version = version("zarr")
    if int(zarr_version.split(".", 1)[0]) < 3:
        raise RuntimeError(
            f"spikepack Zarr output requires zarr>=3 (found {zarr_version}); run: "
            "python -m pip install --upgrade 'zarr>=3'"
        )

    source_times, source_clusters = load_alf_spikes(alf_probe_folder)
    source_cluster_ids = np.unique(source_clusters)
    if good_only:
        if bombcell_labels_path is None:
            raise ValueError("bombcell_labels_path is required with good_only=True")
        times, clusters, cluster_ids = select_good_spikes(
            source_times,
            source_clusters,
            Path(bombcell_labels_path),
        )
    else:
        times, clusters = source_times, source_clusters
        cluster_ids = source_cluster_ids
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-"))

    try:
        write_zarr(
            temporary,
            times_seconds=times,
            labels=clusters,
            quantization_us=quantization_us,
            chunk_size=chunk_size,
            extra_meta={
                "source_format": "ALF",
                "source_folder": str(alf_probe_folder.resolve()),
                "unit_filter": "good_only" if good_only else "all",
                "bombcell_labels": (
                    str(Path(bombcell_labels_path).resolve())
                    if good_only and bombcell_labels_path is not None
                    else None
                ),
            },
        )
        decoded = read_zarr(temporary)
        decoded_times = np.asarray(decoded["times"])
        decoded_labels = np.asarray(decoded["labels"])

        if decoded_times.shape != times.shape or decoded_labels.shape != clusters.shape:
            raise RuntimeError("Round-trip changed the number of spikes")
        if not np.array_equal(decoded_labels, clusters):
            raise RuntimeError("Round-trip changed one or more cluster IDs")
        if good_only and not np.isin(decoded_labels, cluster_ids).all():
            raise RuntimeError("Round-trip contains a non-good cluster ID")

        max_error_us = (
            float(np.max(np.abs(decoded_times - times))) * 1e6 if times.size else 0.0
        )
        tolerance_us = quantization_us / 2 + 1e-6
        if max_error_us > tolerance_us:
            raise RuntimeError(
                f"Round-trip timing error is {max_error_us:.6f} us; "
                f"expected <= {quantization_us / 2:.6f} us"
            )

        source_bytes = int(times.nbytes + clusters.nbytes)
        compressed_bytes = directory_size(temporary)
        summary: dict[str, int | float | str | bool] = {
            "source_folder": str(alf_probe_folder.resolve()),
            "output_folder": str(output.resolve()),
            "unit_filter": "good_only" if good_only else "all",
            "n_source_spikes": int(source_times.size),
            "n_spikes": int(times.size),
            "n_source_clusters": int(source_cluster_ids.size),
            "n_clusters": int(cluster_ids.size),
            "quantization_us": quantization_us,
            "chunk_size": chunk_size,
            "container": "zarr",
            "max_timing_error_us": max_error_us,
            "cluster_labels_exact": True,
            "source_bytes": source_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": (
                float(source_bytes / compressed_bytes) if compressed_bytes else 0.0
            ),
        }
        (temporary / "validation.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

        _publish_store(temporary, output, overwrite=overwrite)
        return summary
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def batch_spikepack(root: Path, *, quantization_us: int, chunk_size: int,
                    good_only: bool, dry_run: bool,
                    replace_different: bool = False) -> int:
    """Process recorded probes; replace valid outputs only when explicitly asked."""
    if not root.is_dir():
        raise FileNotFoundError(f"Data root not found: {root}")
    probes = sorted({
        probe for pattern in ("*/????_??_??/rec/probe*", "*/????_??_??/Rec/probe*")
        for probe in root.glob(pattern) if probe.is_dir()
    })
    counts = {"created": 0, "replaced": 0, "existing": 0, "existing_different": 0,
              "unprocessed": 0, "failed": 0}
    for rec_probe in probes:
        session = rec_probe.parent.parent
        name = f"{session.parent.name}_{session.name}/{rec_probe.name}"
        alf = session / "alf" / rec_probe.name
        labels = session / "bombcell" / rec_probe.name / "bombcell_labels.csv"
        output = session / "spikepack" / f"{rec_probe.name}.zarr"
        if not (alf / "spikes.times.npy").is_file() or not (alf / "spikes.clusters.npy").is_file():
            print(f"SKIP {name}: no ALF spikes yet", flush=True)
            counts["unprocessed"] += 1
            continue
        if good_only and not labels.is_file():
            print(f"FAIL {name}: Bombcell labels missing", flush=True)
            counts["failed"] += 1
            continue
        replacing = False
        if output.exists():
            try:
                with (output / "validation.json").open(encoding="utf-8") as stream:
                    validation = json.load(stream)
                if (
                    validation.get("cluster_labels_exact") is not True
                    or float(validation.get("max_timing_error_us", float("inf")))
                    > float(validation.get("quantization_us", 0)) / 2 + 1e-6
                ):
                    raise ValueError("existing validation is incomplete or invalid")
                expected_filter = "good_only" if good_only else "all"
                if (validation.get("unit_filter") != expected_filter
                        or validation.get("quantization_us") != quantization_us):
                    if replace_different:
                        replacing = True
                    else:
                        print(f"EXISTS-DIFFERENT {name}: validated output preserved; "
                              "filter or quantization differs", flush=True)
                        counts["existing_different"] += 1
                else:
                    print(f"EXISTS {name}: validated Spikepack already present", flush=True)
                    counts["existing"] += 1
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"FAIL {name}: existing output requires review ({exc})", flush=True)
                counts["failed"] += 1
            if not replacing:
                continue
        if dry_run:
            print(f"{'PLAN-REPLACE' if replacing else 'PLAN'} {name}: {alf} -> {output}", flush=True)
            counts["replaced" if replacing else "created"] += 1
            continue
        try:
            summary = compress_alf_spikes(
                alf, output, quantization_us=quantization_us,
                chunk_size=chunk_size, good_only=good_only,
                bombcell_labels_path=labels if good_only else None,
                overwrite=replacing,
            )
            print(f"{'REPLACED' if replacing else 'DONE'} {name}: {summary['n_spikes']:,} spikes, "
                  f"{summary['compression_ratio']:.2f}x", flush=True)
            counts["replaced" if replacing else "created"] += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}", flush=True)
            counts["failed"] += 1
    print(json.dumps({"dry_run": dry_run, "probes_found": len(probes), **counts}), flush=True)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress ALF spikes with Zarr 3")
    parser.add_argument("alf_probe_folder", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--batch-root", type=Path, help="Process all probes under a data root")
    parser.add_argument("--dry-run", action="store_true", help="Show batch actions without writing")
    parser.add_argument("--replace-different", action="store_true",
                        help="In batch mode, rebuild validated stores with different filtering or quantization")
    parser.add_argument("--quantization-us", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--good-only", action="store_true")
    parser.add_argument("--bombcell-labels", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_root is not None:
        if args.alf_probe_folder or args.output or args.bombcell_labels or args.overwrite:
            parser.error("--batch-root cannot be combined with single-probe paths, --bombcell-labels or --overwrite")
        raise SystemExit(batch_spikepack(
            args.batch_root, quantization_us=args.quantization_us,
            chunk_size=args.chunk_size, good_only=args.good_only,
            dry_run=args.dry_run, replace_different=args.replace_different,
        ))
    if args.alf_probe_folder is None or args.output is None:
        parser.error("provide ALF_FOLDER and OUTPUT, or use --batch-root")
    if args.dry_run:
        parser.error("--dry-run requires --batch-root")
    if args.replace_different:
        parser.error("--replace-different requires --batch-root")
    summary = compress_alf_spikes(
        alf_probe_folder=args.alf_probe_folder,
        output=args.output,
        quantization_us=args.quantization_us,
        chunk_size=args.chunk_size,
        good_only=args.good_only,
        bombcell_labels_path=args.bombcell_labels,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary))


