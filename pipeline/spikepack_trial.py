"""Compress and validate one exported ALF spike train with spikepack.

This is intentionally independent from the main processing pipeline. It reads
``spikes.times.npy`` and ``spikes.clusters.npy`` from one ``alf/probeXX``
folder and writes a new spikepack shard without modifying the ALF arrays.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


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


def dense_cluster_labels(clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return dense labels and the original cluster ID for each dense label."""
    cluster_ids = np.unique(clusters)
    if np.array_equal(cluster_ids, np.arange(cluster_ids.size, dtype=cluster_ids.dtype)):
        return clusters, cluster_ids
    labels = np.searchsorted(cluster_ids, clusters)
    return labels, cluster_ids


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def compress_alf_spikes(
    alf_probe_folder: Path,
    output: Path,
    quantization_us: int = 100,
    overwrite: bool = False,
) -> dict[str, int | float | str | bool]:
    """Create a spikepack shard and verify its complete round trip."""
    if quantization_us <= 0:
        raise ValueError("quantization_us must be positive")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {output}")

    try:
        from spikepack import read_blosc, write_blosc
    except ImportError as exc:
        raise RuntimeError(
            "spikepack is not installed; run: python -m pip install "
            "git+https://github.com/int-brain-lab/spikepack.git"
        ) from exc

    times, clusters = load_alf_spikes(alf_probe_folder)
    labels, cluster_ids = dense_cluster_labels(clusters)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))

    try:
        write_blosc(
            temporary,
            times_seconds=times,
            labels=labels,
            cluster_ids=cluster_ids,
            quantization_us=quantization_us,
            extra_meta={
                "source_format": "ALF",
                "source_folder": str(alf_probe_folder.resolve()),
            },
        )
        decoded = read_blosc(temporary)
        decoded_times = np.asarray(decoded["times"])
        decoded_labels = np.asarray(decoded["labels"])
        decoded_cluster_ids = np.asarray(decoded["cluster_ids"])

        if decoded_times.shape != times.shape or decoded_labels.shape != labels.shape:
            raise RuntimeError("Round-trip changed the number of spikes")
        if not np.array_equal(decoded_labels, labels):
            raise RuntimeError("Round-trip changed one or more cluster labels")
        if not np.array_equal(decoded_cluster_ids, cluster_ids):
            raise RuntimeError("Round-trip changed one or more original cluster IDs")
        if not np.array_equal(decoded_cluster_ids[decoded_labels], clusters):
            raise RuntimeError("Round-trip changed the per-spike original cluster IDs")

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
            "n_spikes": int(times.size),
            "n_clusters": int(cluster_ids.size),
            "quantization_us": quantization_us,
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

        if output.exists():
            shutil.rmtree(output)
        temporary.replace(output)
        return summary
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def compress_session_spikes(
    sess: dict,
    quantization_us: int = 100,
    overwrite: bool = True,
    stop_on_error: bool = False,
) -> dict:
    """Compress every selected probe after ALF export."""
    session_name = sess["session_name"]
    summaries = sess.setdefault("spikepack_summaries", {})
    print(f"\nExport spikepack: {session_name}")

    for probe, paths in sess["probes"].items():
        tag = f"{session_name} | {probe}"
        try:
            summary = compress_alf_spikes(
                alf_probe_folder=Path(paths["alf_folder"]),
                output=Path(paths["spikepack_folder"]),
                quantization_us=quantization_us,
                overwrite=overwrite,
            )
            summaries[probe] = summary
            print(
                f"[{tag}] done | {summary['n_spikes']:,} spikes | "
                f"{summary['compression_ratio']:.2f}x | "
                f"max error {summary['max_timing_error_us']:.3f} us"
            )
        except Exception as exc:
            if stop_on_error:
                raise
            print(f"[{tag}] failed: {exc}")

    return sess


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test spikepack on one exported alf/probeXX recording."
    )
    parser.add_argument(
        "alf_probe_folder",
        type=Path,
        help="Folder containing spikes.times.npy and spikes.clusters.npy",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output shard (default: <session>/spikepack/<probeXX>)",
    )
    parser.add_argument("--quantization-us", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    alf_probe_folder = args.alf_probe_folder.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else alf_probe_folder.parent.parent / "spikepack" / alf_probe_folder.name
    )
    try:
        summary = compress_alf_spikes(
            alf_probe_folder=alf_probe_folder,
            output=output,
            quantization_us=args.quantization_us,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
