from pathlib import Path
import gc
import hashlib
import shutil
import tempfile
import json
import os
from time import perf_counter, sleep

import numpy as np
import pandas as pd
import spikeglx
from scipy.signal import correlate

from spikeinterface.extractors import read_cbin_ibl
import spikeinterface.preprocessing as spre
from spikeinterface.sortingcomponents.motion import interpolate_motion
from spikeinterface.sorters import run_sorter, get_default_sorter_params
import spikeinterface.full as si
from spikeinterface.exporters import export_to_ibl_gui
import spikeinterface.curation as sc


# Bombcell thresholds refer to output columns, while SpikeInterface computes
# some of those columns together under a single metric name.
_BOMBCELL_QUALITY_METRIC_GROUPS = {
    "amplitude_median": "amplitude_median",
    "snr": "snr",
    "amplitude_cutoff": "amplitude_cutoff",
    "num_spikes": "num_spikes",
    "sliding_rp_violation": "sliding_rp_violation",
    "presence_ratio": "presence_ratio",
    "drift_ptp": "drift",
}

_BOMBCELL_TEMPLATE_METRIC_GROUPS = {
    "num_positive_peaks": "number_of_peaks",
    "num_negative_peaks": "number_of_peaks",
    "peak_to_trough_duration": "peak_to_trough_duration",
    "waveform_baseline_flatness": "waveform_baseline_flatness",
    "peak_after_to_trough_ratio": "waveform_ratios",
    "exp_decay": "exp_decay",
    "peak_before_to_trough_ratio": "waveform_ratios",
    "peak_before_width": "waveform_widths",
    "trough_width": "waveform_widths",
    "peak_before_to_peak_after_ratio": "waveform_ratios",
    "main_peak_to_trough_ratio": "waveform_ratios",
}

# ``export_to_ibl_gui`` uses these columns in its default good-unit query.
# The ISI metric is not part of the active Bombcell thresholds, so it must be
# requested explicitly when building the analyzer.
_IBL_EXPORT_QUALITY_METRICS = {
    "amplitude_median": "amplitude_median",
    "amplitude_cutoff": "amplitude_cutoff",
    "isi_violations_ratio": "isi_violation",
}
_IBL_EXPORT_QUALITY_METRIC_GROUPS = list(
    dict.fromkeys(_IBL_EXPORT_QUALITY_METRICS.values())
)


def _threshold_is_enabled(threshold: dict) -> bool:
    return threshold.get("greater") is not None or threshold.get("less") is not None


def get_bombcell_metric_plan(thresholds: dict) -> tuple[list[str], list[str]]:
    """Return only the SpikeInterface metric groups used by active thresholds."""
    quality_groups = []
    template_groups = []
    unknown_metrics = []

    for category in ("noise", "mua", "non-somatic"):
        for metric_name, threshold in thresholds.get(category, {}).items():
            if not _threshold_is_enabled(threshold):
                continue
            if metric_name in _BOMBCELL_QUALITY_METRIC_GROUPS:
                quality_groups.append(_BOMBCELL_QUALITY_METRIC_GROUPS[metric_name])
            elif metric_name in _BOMBCELL_TEMPLATE_METRIC_GROUPS:
                template_groups.append(_BOMBCELL_TEMPLATE_METRIC_GROUPS[metric_name])
            else:
                unknown_metrics.append(metric_name)

    if unknown_metrics:
        raise ValueError(
            "No SpikeInterface metric mapping for active Bombcell thresholds: "
            + ", ".join(sorted(set(unknown_metrics)))
        )

    # dict.fromkeys preserves a stable computation order while removing duplicates.
    return list(dict.fromkeys(quality_groups)), list(dict.fromkeys(template_groups))


def count_bombcell_invalid_metrics(metrics: pd.DataFrame, thresholds: dict) -> int:
    """Count units with NaN/Inf in active metrics without changing their labels."""
    required_metrics = list(
        dict.fromkeys(
            metric_name
            for category in ("noise", "mua")
            for metric_name, threshold in thresholds.get(category, {}).items()
            if _threshold_is_enabled(threshold)
        )
    )
    missing_metrics = [name for name in required_metrics if name not in metrics.columns]
    if missing_metrics:
        raise ValueError(
            "Missing metrics required by active Bombcell thresholds: "
            + ", ".join(missing_metrics)
        )

    if not required_metrics:
        return 0
    values = metrics[required_metrics].apply(pd.to_numeric, errors="coerce")
    invalid_units = ~np.isfinite(values.to_numpy(dtype=float)).all(axis=1)
    return int(invalid_units.sum())


def summarize_bombcell_labels(labels: pd.DataFrame) -> dict[str, int]:
    """Aggregate somatic/non-somatic labels into good, MUA and noise counts."""
    values = labels["bombcell_label"]
    return {
        "good": int(values.isin(["good", "non_soma_good"]).sum()),
        "mua": int(values.isin(["mua", "non_soma_mua"]).sum()),
        "noise": int(values.eq("noise").sum()),
    }


from pathlib import Path
import spikeglx


def compress_recordings(sess, keep_original=False):
    """
    Compress Neuropixels .ap.bin and .lf.bin files for each probe.

    keep_original=True  -> keep raw .bin files
    keep_original=False -> delete raw .bin files after compression
    """
    session = sess["session_name"]
    probes = sess["probes"]

    for probe, P in probes.items():
        rec_folder = Path(P["rec_folder"])
        tag = f"{session} | {probe}"

        if not rec_folder.exists():
            print(f"[{tag}] rec_folder not found")
            continue

        bin_files = list(rec_folder.rglob("*.ap.bin")) + list(rec_folder.rglob("*.lf.bin"))

        if len(bin_files) == 0:
            print(f"[{tag}] no .bin files found")
            continue

        print(f"[{tag}] compressing | keep_original={keep_original}")

        for f in bin_files:
            cbin_file = f.with_suffix(".cbin")
            ch_file = f.with_suffix(".ch")

            try:
                if cbin_file.exists() and ch_file.exists():
                    if keep_original:
                        print(f"[{tag}] already compressed, keeping raw: {f.name}")
                        continue

                    print(f"[{tag}] verifying existing compression: {cbin_file.name}")
                    compressed_reader = spikeglx.Reader(cbin_file)
                    try:
                        with ch_file.open("r", encoding="utf-8") as stream:
                            compression_info = json.load(stream)

                        compressed_source_sha1 = compression_info.get("sha1_uncompressed")
                        acquisition_sha1 = getattr(compressed_reader.meta, "fileSHA1", None)

                        if (
                            compressed_source_sha1 is not None
                            and acquisition_sha1 is not None
                            and compressed_source_sha1.upper() != acquisition_sha1.upper()
                        ):
                            raise RuntimeError(
                                f"compressed source hash does not match metadata for {f.name}"
                            )

                        if not compressed_reader.verify_hash():
                            raise RuntimeError(f"compressed hash verification failed for {f.name}")
                    finally:
                        compressed_reader.close()

                    print(f"[{tag}] deleting verified raw file: {f.name}")
                    f.unlink()
                    continue

                if cbin_file.exists() or ch_file.exists():
                    raise RuntimeError(
                        f"partial compression output found for {f.name}; "
                        "remove or inspect the incomplete .cbin/.ch pair before retrying"
                    )

                print(f"[{tag}] compressing {f.name}")

                # Important: we always ask spikeglx to keep the original.
                # We control deletion ourselves below, in one clean place.
                sr = spikeglx.Reader(f)
                try:
                    sr.compress_file(keep_original=True)
                finally:
                    # On Windows the raw file cannot be deleted while Reader
                    # still holds an open file handle.
                    sr.close()

                if keep_original is False and f.exists():
                    print(f"[{tag}] deleting raw file: {f.name}")
                    f.unlink()

            except Exception as e:
                print(f"[{tag}] error on {f.name}: {e}")

    return sess


def build_paths(session_name: str, data_root: Path) -> dict:
    """
    Build all session paths and create output folders if needed.
    """
    mouse, date = session_name.split("_", 1)

    base_folder = data_root / mouse / date

    rec_root = base_folder / "rec"
    ks_root = base_folder / "ks"
    alf_root = base_folder / "alf"
    spikepack_root = base_folder / "spikepack"
    analyzer_root = base_folder / "sorting_analyzer"
    bombcell_root = base_folder / "bombcell"
    motion_root = base_folder / "motion"
    preprocessed_root = base_folder / "preprocessed"
    shift_path = base_folder / "shift.txt"

    if not (rec_root / "probe00").is_dir():
        raise FileNotFoundError(f"[{session_name}] Missing folder: {rec_root / 'probe00'}")

    present_probes = ["probe00"] + (["probe01"] if (rec_root / "probe01").is_dir() else [])
    multi_probe = len(present_probes) > 1

    probes = {}
    for p in present_probes:
        probe_idx = int(p.replace("probe", ""))

        rec_folder = rec_root / p
        ks_folder = ks_root / p
        alf_folder = alf_root / p
        spikepack_folder = spikepack_root / f"{p}.zarr"
        analyzer_folder = analyzer_root / p
        bombcell_folder = bombcell_root / p
        motion_folder = motion_root / p
        preprocessed_folder = preprocessed_root / p

        ks_folder.mkdir(parents=True, exist_ok=True)
        alf_folder.mkdir(parents=True, exist_ok=True)
        analyzer_folder.mkdir(parents=True, exist_ok=True)
        bombcell_folder.mkdir(parents=True, exist_ok=True)

        probes[p] = {
            "probe": p,
            "probe_idx": probe_idx,
            "rec_folder": rec_folder,
            "ks_folder": ks_folder,
            "alf_folder": alf_folder,
            "spikepack_folder": spikepack_folder,
            "analyzer_folder": analyzer_folder,
            "bombcell_folder": bombcell_folder,
            "motion_folder": motion_folder,
            "preprocessed_folder": preprocessed_folder,
            "recording_json": ks_folder / "recording.json",
            "sorting_json": ks_folder / "sorting.json",
            "output_folder": ks_folder,
        }

    p0 = probes["probe00"]

    return {
        "session_name": session_name,
        "mouse": mouse,
        "date": date,
        "base_folder": base_folder,
        "rec_folder": p0["rec_folder"],
        "ks_folder": p0["ks_folder"],
        "alf_folder": p0["alf_folder"],
        "spikepack_folder": p0["spikepack_folder"],
        "analyzer_folder": p0["analyzer_folder"],
        "bombcell_folder": p0["bombcell_folder"],
        "shift_path": shift_path,
        "recording_json": p0["recording_json"],
        "sorting_json": p0["sorting_json"],
        "output_folder": p0["output_folder"],
        "present_probes": present_probes,
        "multi_probe": multi_probe,
        "probes": probes,
    }


def load_recordings(sess: dict) -> dict:
    """
    Load AP recordings from compressed cbin files.
    """
    print(f"\nLoading: {sess['session_name']}")

    sess["recordings"] = {}

    for probe, P in sess["probes"].items():
        print(f"  {probe}")
        rec = read_cbin_ibl(
            P["rec_folder"],
            stream_name="ap",
        )
        sess["recordings"][probe] = rec

    return sess


def prepare_recordings_for_dredge(sess: dict) -> dict:
    """Build separate broadband sorting and filtered DREDge branches."""
    print(f"\nPreprocess before DREDge: {sess['session_name']}")

    recordings = sess["recordings"]
    sorting_recordings = {}
    motion_recordings = {}
    preprocess_info = {}

    for probe_name, rec in recordings.items():
        print(f"  {probe_name}")

        phase_corrected = spre.phase_shift(rec)

        bad_channel_ids, channel_labels = spre.detect_bad_channels(
            phase_corrected,
            method="coherence+psd",
        )

        print(f"    bad channels: {len(bad_channel_ids)}")

        sorting_recording = phase_corrected
        if len(bad_channel_ids) > 0:
            sorting_recording = spre.interpolate_bad_channels(
                sorting_recording,
                bad_channel_ids=bad_channel_ids,
            )

        sorting_recording = spre.common_reference(
            sorting_recording,
            operator="median",
            reference="global",
        )

        # DREDge sees only a temporary high-pass view of the broadband sorting
        # signal. Kilosort later filters the corrected sorting signal once.
        motion_recording = spre.highpass_filter(
            sorting_recording,
            freq_min=300,
        )

        sorting_recordings[probe_name] = sorting_recording
        motion_recordings[probe_name] = motion_recording
        preprocess_info[probe_name] = {
            "bad_channel_ids": list(bad_channel_ids),
            "channel_labels": list(channel_labels),
            "n_bad_channels": len(bad_channel_ids),
        }

    sess["recordings"] = sorting_recordings
    sess["motion_estimation_recordings"] = motion_recordings
    sess["preprocess_info"] = preprocess_info

    return sess


def estimate_dredge_motion(
    sess: dict,
    preset: str = "dredge",
    overwrite: bool = True,
    n_jobs: int = 1,
    chunk_duration: str = "1s",
) -> dict:
    """Estimate one non-rigid DREDge motion field per probe."""
    print(f"\nDREDge motion estimation: {sess['session_name']}")
    motions = {}

    for probe, recording in sess["motion_estimation_recordings"].items():
        motion_folder = Path(sess["probes"][probe]["motion_folder"])
        print(f"  {probe} | preset={preset}")
        motions[probe] = spre.compute_motion(
            recording,
            preset=preset,
            folder=motion_folder,
            overwrite=overwrite,
            progress_bar=False,
            n_jobs=n_jobs,
            chunk_duration=chunk_duration,
        )

    sess["motions"] = motions
    return sess


def apply_dredge_motion(
    sess: dict,
    interpolation_kwargs: dict | None = None,
) -> dict:
    """Apply DREDge motion fields to the broadband sorting recordings."""
    if interpolation_kwargs is None:
        interpolation_kwargs = {}

    print(f"\nDREDge motion interpolation: {sess['session_name']}")
    corrected_recordings = {}
    for probe, recording in sess["recordings"].items():
        print(f"  {probe}")
        float_recording = spre.astype(recording, dtype="float32")
        corrected_recordings[probe] = interpolate_motion(
            float_recording,
            sess["motions"][probe],
            **interpolation_kwargs,
        )

    sess["recordings"] = corrected_recordings
    sess.pop("motion_estimation_recordings", None)
    return sess


def get_preprocessing_signature(
    dredge_preset: str,
    interpolation_kwargs: dict,
) -> str:
    """Return the unique signature of the current preprocessing recipe."""
    recipe = {
        "spikeinterface_version": si.__version__,
        "ordered_preprocessing": [
            {"phase_shift": {}},
            {"bad_channel_detection": {"method": "coherence+psd"}},
            {"bad_channel_interpolation": {}},
            {"common_reference": {"operator": "median", "reference": "global"}},
            {"dredge_estimation_view_highpass_hz": 300},
        ],
        "dredge_preset": dredge_preset,
        "dredge_interpolation": interpolation_kwargs,
        "sorting_branch_frequency_filter": None,
    }
    return hashlib.sha256(
        json.dumps(recipe, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def load_preprocessed_recordings(
    sess: dict,
    preprocessing_signature: str,
) -> bool:
    """Load all corrected recordings only when the cache is complete and current."""
    loaded_recordings = {}
    preprocessed_folders = {}

    for probe, source_recording in sess["recordings"].items():
        folder = Path(sess["probes"][probe]["preprocessed_folder"]).resolve()
        manifest_path = folder / "cache_manifest.json"
        if not folder.is_dir() or not manifest_path.is_file():
            return False

        try:
            with manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
            if manifest.get("preprocessing_signature") != preprocessing_signature:
                print(f"[{sess['session_name']} | {probe}] preprocessing recipe changed")
                return False

            cached = si.load(folder)
            expected = {
                "num_channels": source_recording.get_num_channels(),
                "num_samples": source_recording.get_total_samples(),
                "sampling_frequency": source_recording.get_sampling_frequency(),
            }
            if any(manifest.get(key) != value for key, value in expected.items()):
                print(f"[{sess['session_name']} | {probe}] source recording changed")
                return False
            if (
                cached.get_num_channels() != expected["num_channels"]
                or cached.get_total_samples() != expected["num_samples"]
                or cached.get_sampling_frequency() != expected["sampling_frequency"]
            ):
                print(f"[{sess['session_name']} | {probe}] corrected recording is incomplete")
                return False
        except Exception as error:
            print(
                f"[{sess['session_name']} | {probe}] corrected recording cannot be loaded: "
                f"{error}"
            )
            return False

        loaded_recordings[probe] = cached
        preprocessed_folders[probe] = folder

    sess["recordings"] = loaded_recordings
    sess["preprocessed_folders"] = preprocessed_folders
    print(f"\nReusing corrected recordings: {sess['session_name']}")
    return True


def materialize_preprocessed_recordings(
    sess: dict,
    preprocessing_signature: str,
    n_jobs: int = 1,
    chunk_duration: str = "1s",
    overwrite: bool = True,
) -> dict:
    """Persist motion-corrected recordings for sorting and analyzer reloads."""
    session = sess["session_name"]
    recordings = sess["recordings"]
    preprocessed_folders = dict(sess.get("preprocessed_folders", {}))
    cached_recordings = {}

    print(f"\nMaterialize corrected recordings: {session}")

    for probe, recording in recordings.items():
        tag = f"{session} | {probe}"
        cache_root = (Path(sess["base_folder"]) / "preprocessed").resolve()
        cache_folder = Path(sess["probes"][probe]["preprocessed_folder"]).resolve()
        cache_manifest = cache_folder / "cache_manifest.json"
        cache_root.mkdir(parents=True, exist_ok=True)
        provenance = recording.to_dict(relative_to=cache_root, recursive=True)
        signature = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, default=str).encode("utf-8")
        )
        motion = sess["motions"][probe]
        signature.update(np.ascontiguousarray(motion.spatial_bins_um).tobytes())
        for displacement, temporal_bins in zip(
            motion.displacement,
            motion.temporal_bins_s,
        ):
            signature.update(np.ascontiguousarray(displacement).tobytes())
            signature.update(np.ascontiguousarray(temporal_bins).tobytes())
        cache_signature = signature.hexdigest()
        if cache_folder.parent != cache_root:
            raise RuntimeError(f"[{tag}] unsafe cache path: {cache_folder}")

        if cache_folder.exists():
            try:
                with cache_manifest.open("r", encoding="utf-8") as stream:
                    manifest = json.load(stream)
                if manifest.get("preprocessing_signature") != preprocessing_signature:
                    raise ValueError("preprocessing recipe mismatch")
                if manifest.get("preprocessing_sha256") != cache_signature:
                    raise ValueError("preprocessing signature mismatch")
                cached = si.load(cache_folder)
                same_shape = (
                    cached.get_num_channels() == recording.get_num_channels()
                    and cached.get_total_samples() == recording.get_total_samples()
                    and cached.get_dtype() == recording.get_dtype()
                )
                if not same_shape:
                    raise ValueError("cached recording attributes" + " shape/dtype mismatch")
            except Exception:
                if not overwrite:
                    raise FileExistsError(f"[{tag}] invalid cache exists: {cache_folder}")
                print(f"[{tag}] replacing incompatible corrected recording")
                shutil.rmtree(cache_folder)
            else:
                print(f"[{tag}] reusing identical corrected recording")
                cached_recordings[probe] = cached
                preprocessed_folders[probe] = cache_folder
                continue

        dtype = np.dtype(recording.get_dtype())
        estimated_bytes = (
            recording.get_total_samples()
            * recording.get_num_channels()
            * dtype.itemsize
        )
        free_bytes = shutil.disk_usage(cache_root).free
        if free_bytes < int(estimated_bytes * 1.1):
            raise RuntimeError(
                f"[{tag}] insufficient free space for cache: "
                f"need about {estimated_bytes / 2**30:.1f} GiB, "
                f"available {free_bytes / 2**30:.1f} GiB"
            )

        print(
            f"[{tag}] writing corrected recording | "
            f"estimated={estimated_bytes / 2**30:.1f} GiB | workers={n_jobs}"
        )
        start = perf_counter()
        cached = recording.save(
            folder=cache_folder,
            format="binary",
            n_jobs=n_jobs,
            chunk_duration=chunk_duration,
            progress_bar=False,
        )
        cache_manifest.write_text(
            json.dumps(
                {
                    "preprocessing_sha256": cache_signature,
                    "preprocessing_signature": preprocessing_signature,
                    "dtype": dtype.str,
                    "estimated_bytes": estimated_bytes,
                    "num_channels": recording.get_num_channels(),
                    "num_samples": recording.get_total_samples(),
                    "sampling_frequency": recording.get_sampling_frequency(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        elapsed = perf_counter() - start
        print(f"[{tag}] corrected recording ready in {elapsed / 60:.1f} min")

        cached_recordings[probe] = cached
        preprocessed_folders[probe] = cache_folder

    sess["recordings"] = cached_recordings
    sess["preprocessed_folders"] = preprocessed_folders
    return sess


def remove_preprocessed_recording(sess: dict, probe: str) -> None:
    """Remove a completed probe's materialized signal and stale recording links."""
    base_folder = Path(sess["base_folder"]).resolve()
    preprocessed_root = (base_folder / "preprocessed").resolve()
    folder = Path(sess["probes"][probe]["preprocessed_folder"]).resolve()
    if folder.parent != preprocessed_root or folder.name != probe:
        raise RuntimeError(f"Refusing to remove unsafe preprocessed path: {folder}")

    # SpikeInterface sorting extractors register their recording in memory.
    # Release the sorting first, otherwise its registered BinaryRecording can
    # keep the raw cache file open on Windows after all computations finished.
    sorting = sess.get("sortings", {}).pop(probe, None)
    if sorting is not None and hasattr(sorting, "_recording"):
        sorting._recording = None
    del sorting

    recording = sess.get("recordings", {}).pop(probe, None)
    for segment in getattr(recording, "_recording_segments", []):
        file_handle = getattr(segment, "file", None)
        if file_handle is not None and not file_handle.closed:
            file_handle.close()
    del recording
    gc.collect()

    if folder.is_dir():
        for attempt in range(10):
            try:
                shutil.rmtree(folder)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                gc.collect()
                sleep(2)

    if preprocessed_root.is_dir() and not any(preprocessed_root.iterdir()):
        preprocessed_root.rmdir()

    stale_recording_links = (
        Path(sess["probes"][probe]["ks_folder"]) / "recording.json",
        Path(sess["probes"][probe]["ks_folder"]) / "spikeinterface_recording.json",
        Path(sess["probes"][probe]["analyzer_folder"]) / "recording.json",
        Path(sess["probes"][probe]["analyzer_folder"]) / "recording.pickle",
    )
    for link in stale_recording_links:
        if link.is_file():
            link.unlink()

    sess.get("preprocessed_folders", {}).pop(probe, None)
    print(f"[{sess['session_name']} | {probe}] preprocessed recording removed")


def run_kilosort4(
    sess: dict,
    params: dict | None = None,
    remove_existing_folder: bool = True,
    probes: list[str] | None = None,
) -> dict:
    """
    Run Kilosort4 on all loaded probes and save JSON metadata.
    """
    if params is None:
        params = get_default_sorter_params("kilosort4")

    print(f"\nKilosort4: {sess['session_name']}")

    recordings = sess["recordings"]
    sess.setdefault("sortings", {})

    for probe, recording in recordings.items():
        if probes is not None and probe not in probes:
            continue
        print(f"  {probe}")

        P = sess["probes"][probe]
        ks_folder = Path(P["ks_folder"])
        ks_folder.mkdir(parents=True, exist_ok=True)

        recording_json = ks_folder / "recording.json"
        sorting_json = ks_folder / "sorting.json"

        try:
            sorting = run_sorter(
                sorter_name="kilosort4",
                recording=recording,
                folder=ks_folder,
                remove_existing_folder=remove_existing_folder,
                verbose=False,
                **params,
            )

            recording.dump_to_json(recording_json, relative_to=ks_folder)
            sorter_recording_json = ks_folder / "spikeinterface_recording.json"
            if sorter_recording_json.is_file():
                recording.dump_to_json(
                    sorter_recording_json,
                    relative_to=ks_folder,
                )
            sorting.dump_to_json(sorting_json, relative_to=ks_folder)

            sess["sortings"][probe] = sorting
            P["recording_json"] = recording_json
            P["sorting_json"] = sorting_json

            print("    done")

        except Exception as e:
            print(f"    failed: {e}")
            sess.setdefault("error_sorting", {})
            sess["error_sorting"][probe] = str(e)

    return sess


def load_existing_sortings(sess: dict, probes: list[str] | None = None) -> dict:
    """Load previously saved Kilosort sorting extractors."""
    sess.setdefault("sortings", {})
    selected_probes = sess["probes"] if probes is None else probes
    for probe in selected_probes:
        sorting_json = Path(sess["probes"][probe]["sorting_json"])
        if not sorting_json.is_file():
            raise FileNotFoundError(
                f"[{sess['session_name']} | {probe}] Missing Kilosort output: "
                f"{sorting_json}"
            )
        sess["sortings"][probe] = si.load(
            sorting_json,
            base_folder=sorting_json.parent,
        )
    return sess


def build_sorting_analyzers(
    sess: dict,
    stop_on_error: bool = False,
    n_jobs: int = 1,
    chunk_duration: str = "1s",
    overwrite: bool = True,
    thresholds: dict | None = None,
    probes_to_process: list[str] | None = None,
) -> dict:
    """
    Build and compute a SortingAnalyzer for each probe.
    """
    session = sess["session_name"]
    probes = sess["probes"]
    recordings = sess["recordings"]
    sortings = sess["sortings"]

    analyzer_folders = dict(sess.get("analyzer_folders", {}))

    print(f"\nAnalyzer: {session}")

    for probe, P in probes.items():
        if probes_to_process is not None and probe not in probes_to_process:
            continue
        tag = f"{session} | {probe}"

        if probe not in recordings:
            msg = f"[{tag}] missing recording"
            if stop_on_error:
                raise KeyError(msg)
            print(msg)
            continue

        if probe not in sortings:
            msg = f"[{tag}] missing sorting"
            if stop_on_error:
                raise KeyError(msg)
            print(msg)
            continue

        try:
            recording = recordings[probe]
            sorting = sortings[probe]
            analyzer_folder = Path(P["analyzer_folder"])
            analyzer_folder.parent.mkdir(parents=True, exist_ok=True)

            print(f"[{tag}] computing analyzer")

            analyzer = si.create_sorting_analyzer(
                sorting=sorting,
                recording=recording,
                format="binary_folder",
                folder=analyzer_folder,
                overwrite=overwrite,
                n_jobs=n_jobs,
                chunk_duration=chunk_duration,
                progress_bar=False,
            )

            if thresholds is None:
                raise ValueError("Explicit Bombcell thresholds are required")
            active_thresholds = thresholds
            quality_metric_names, template_metric_names = get_bombcell_metric_plan(
                active_thresholds
            )
            quality_metric_names = list(
                dict.fromkeys(
                    quality_metric_names + _IBL_EXPORT_QUALITY_METRIC_GROUPS
                )
            )

            analyzer.compute(
                [
                    "random_spikes",
                    "waveforms",
                    "templates",
                    "spike_amplitudes",
                    "spike_locations",
                    "noise_levels",
                ],
                n_jobs=n_jobs,
                chunk_duration=chunk_duration,
                progress_bar=False,
            )
            analyzer.compute(
                "template_metrics",
                metric_names=template_metric_names,
                n_jobs=n_jobs,
                chunk_duration=chunk_duration,
                progress_bar=False,
            )
            analyzer.compute(
                "quality_metrics",
                metric_names=quality_metric_names,
                n_jobs=n_jobs,
                chunk_duration=chunk_duration,
                progress_bar=False,
            )

            analyzer_folders[probe] = analyzer_folder
            print(f"[{tag}] done")

        except Exception as e:
            msg = f"[{tag}] failed: {e}"
            if stop_on_error:
                raise
            print(msg)

    sess["analyzer_folders"] = analyzer_folders
    return sess


def export_alf(
    sess: dict,
    stop_on_error: bool = False,
    n_jobs: int = 1,
    chunk_duration: str = "1s",
    remove_existing: bool = True,
    histology_source_root: Path | None = None,
) -> dict:
    """
    Export each SortingAnalyzer to IBL GUI format.
    """
    session = sess["session_name"]
    probes = sess["probes"]
    analyzer_folders = sess["analyzer_folders"]

    print(f"\nExport ALF: {session}")

    for probe, P in probes.items():
        tag = f"{session} | {probe}"

        try:
            analyzer_folder = Path(analyzer_folders[probe])
            alf_folder = Path(P["alf_folder"])

            if not analyzer_folder.exists():
                raise FileNotFoundError(f"analyzer folder not found: {analyzer_folder}")

            if alf_folder.exists() and remove_existing:
                shutil.rmtree(alf_folder)

            alf_folder.mkdir(parents=True, exist_ok=True)

            print(f"[{tag}] exporting")

            analyzer = si.load_sorting_analyzer(analyzer_folder)
            if not analyzer.has_extension("quality_metrics"):
                raise ValueError(
                    "Analyzer has no quality_metrics extension; rebuild it with "
                    "--analyzer-only"
                )

            quality_metrics = analyzer.get_extension("quality_metrics").get_data()
            required_quality_metrics = {
                *_IBL_EXPORT_QUALITY_METRICS,
                "sliding_rp_violation",
            }
            missing_quality_metrics = sorted(
                required_quality_metrics - set(quality_metrics.columns)
            )
            if missing_quality_metrics:
                raise ValueError(
                    "Analyzer is missing required quality metrics: "
                    + ", ".join(missing_quality_metrics)
                    + ". Rebuild it with --analyzer-only"
                )

            export_to_ibl_gui(
                sorting_analyzer=analyzer,
                output_folder=alf_folder,
                lfp_recording=None,
                remove_if_exists=True,
                verbose=True,
                n_jobs=n_jobs,
                chunk_duration=chunk_duration,
                progress_bar=False,
            )

            if histology_source_root is not None:
                source_alf = (
                    Path(histology_source_root)
                    / sess["mouse"]
                    / sess["date"]
                    / "alf"
                    / probe
                )
                copied_histology = []
                for filename in (
                    "channel_locations.json",
                    "xyz_picks.json",
                    "prev_alignments.json",
                ):
                    source = source_alf / filename
                    if source.is_file():
                        shutil.copy2(source, alf_folder / filename)
                        copied_histology.append(filename)
                if copied_histology:
                    print(f"[{tag}] copied histology: {', '.join(copied_histology)}")

            print(f"[{tag}] done")

        except Exception as e:
            msg = f"[{tag}] failed: {e}"
            if stop_on_error:
                raise
            print(msg)

    return sess


def run_bombcell(
    sess: dict,
    stop_on_error: bool = False,
    thresholds: dict | None = None,
) -> dict:
    """
    Run Bombcell unit labeling from a SortingAnalyzer using SpikeInterface.
    Save labels for each probe in the bombcell folder.
    """
    session = sess["session_name"]
    probes = sess["probes"]

    print(f"\nBombcell: {session}")

    bombcell_outputs = {}

    for probe, P in probes.items():
        tag = f"{session} | {probe}"

        try:
            analyzer_folder = Path(P["analyzer_folder"])
            bombcell_folder = Path(P["bombcell_folder"])
            bombcell_folder.mkdir(parents=True, exist_ok=True)

            print(f"[{tag}] running")

            sorting_analyzer = si.load_sorting_analyzer(analyzer_folder)

            if thresholds is None:
                raise ValueError("Explicit Bombcell thresholds are required")
            active_thresholds = thresholds

            combined_metrics = sorting_analyzer.get_metrics_extension_data()
            invalid_metric_count = count_bombcell_invalid_metrics(
                combined_metrics,
                active_thresholds,
            )

            bombcell_labels = sc.bombcell_label_units(
                sorting_analyzer,
                thresholds=active_thresholds,
                label_non_somatic=True,
                split_non_somatic_good_mua=True,
            )
            bombcell_labels.to_csv(bombcell_folder / "bombcell_labels.csv")

            bombcell_outputs[probe] = {
                "folder": bombcell_folder,
                "labels": bombcell_labels,
            }

            counts = summarize_bombcell_labels(bombcell_labels)
            print(
                f"[{tag}] BOMBCELL | good={counts['good']} | mua={counts['mua']} | "
                f"noise={counts['noise']} | invalid_metrics={invalid_metric_count}"
            )

        except Exception as e:
            msg = f"[{tag}] failed: {e}"
            if stop_on_error:
                raise
            print(msg)

    sess["bombcell_outputs"] = bombcell_outputs
    return sess


def flatten_array_of_arrays(arr):
    out = []
    for x in arr:
        if isinstance(x, (list, np.ndarray)):
            out.extend(list(x))
        elif pd.notna(x):
            out.append(float(x))
    return np.array(out, dtype=float)


def detect_sync_events(
    sync,
    fs,
    threshold=32,
    win_s=1.0,
    min_ones_in_win=2,
    min_silence_s=1.0,
    hold_low_s=1.0,
):
    """
    Detect TTL-like sync events from the sync channel.
    Returns event times in seconds (ephys time base).
    """
    sync = np.asarray(sync)
    if sync.ndim != 1:
        raise ValueError("sync must be a one-dimensional array")
    if fs <= 0:
        raise ValueError("fs must be positive")

    binary = sync if sync.dtype == bool else sync > threshold
    one_idx = np.flatnonzero(binary)
    if one_idx.size == 0:
        return np.array([], dtype=float)

    win_n = max(1, int(round(win_s * fs)))
    min_silence_n = max(0, int(round(min_silence_s * fs)))
    hold_low_n = max(0, int(round(hold_low_s * fs)))

    # Equivalent to np.convolve(binary, ones(win_n), mode="same"), but O(n)
    # instead of O(n * win_n). int32 is sufficient because count <= win_n.
    left_pad = win_n // 2
    right_pad = win_n - 1 - left_pad
    padded = np.pad(binary.astype(np.uint8, copy=False), (left_pad, right_pad))
    cumulative = np.empty(padded.size + 1, dtype=np.int32)
    cumulative[0] = 0
    np.cumsum(padded, dtype=np.int32, out=cumulative[1:])
    count = cumulative[win_n:] - cumulative[:-win_n]
    active = count >= min_ones_in_win

    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(~active & np.r_[False, active[:-1]])
    if active[-1]:
        ends = np.r_[ends, active.size]

    rise_samples = []
    last_end_idx = -10**18
    for start, end in zip(starts, ends):
        # Preserve the previous detector's hold-low plus minimum-silence logic.
        if start - last_end_idx < min_silence_n:
            continue
        first_one_pos = np.searchsorted(one_idx, start)
        if first_one_pos >= one_idx.size:
            continue
        rise_samples.append(one_idx[first_one_pos])
        last_end_idx = end + hold_low_n

    return np.asarray(rise_samples, dtype=float) / fs


def load_sync_line(cbin_path, sync_line=6, chunk_duration_s=100.0):
    """Load one decoded digital sync line from a SpikeGLX file, in chunks."""
    cbin_path = Path(cbin_path)
    with spikeglx.Reader(cbin_path) as reader:
        if reader.nsync < 1:
            raise ValueError(f"No sync channel declared in {cbin_path}")
        if not 0 <= sync_line < 16:
            raise ValueError(f"sync_line must be between 0 and 15, got {sync_line}")

        fs = float(reader.fs)
        n_samples = int(reader.ns)
        chunk_size = max(1, int(round(chunk_duration_s * fs)))
        sync = np.empty(n_samples, dtype=bool)

        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            decoded = reader.read_sync_digital(slice(start, end))
            if sync_line >= decoded.shape[1]:
                raise ValueError(
                    f"Sync line {sync_line} is unavailable in {cbin_path}; "
                    f"decoded shape is {decoded.shape}"
                )
            sync[start:end] = decoded[:, sync_line].astype(bool, copy=False)

    return sync, fs


def correlate_full(x, y):
    return correlate(x, y, mode="full", method="fft")


def fit_linear(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 2:
        raise ValueError("At least two paired timestamps are required")
    x_centered = x - x.mean()
    denominator = np.sum(x_centered * x_centered)
    if denominator == 0:
        raise ValueError("Cannot fit alignment from identical ephys timestamps")
    a = np.sum(x_centered * (y - y.mean())) / denominator
    b = y.mean() - a * x.mean()
    return float(a), float(b)


def nearest_indices(reference, query):
    """Return the index of the closest sorted reference value for each query."""
    reference = np.asarray(reference, dtype=float)
    query = np.asarray(query, dtype=float)
    if reference.size == 0:
        raise ValueError("reference timestamps are empty")

    right = np.searchsorted(reference, query, side="left")
    right = np.clip(right, 0, reference.size - 1)
    left = np.clip(right - 1, 0, reference.size - 1)
    choose_left = np.abs(query - reference[left]) <= np.abs(reference[right] - query)
    return np.where(choose_left, left, right)


def match_events_one_to_one(ephys_events, behavior_events, shift_s, max_diff_s):
    """Mutual-nearest timestamp matching; each event can be used at most once."""
    ephys_events = np.asarray(ephys_events, dtype=float)
    behavior_events = np.asarray(behavior_events, dtype=float)
    shifted_ephys = ephys_events + shift_s

    behavior_to_ephys = nearest_indices(shifted_ephys, behavior_events)
    ephys_to_behavior = nearest_indices(behavior_events, shifted_ephys)
    behavior_indices = np.arange(behavior_events.size)
    mutual = ephys_to_behavior[behavior_to_ephys] == behavior_indices
    close = np.abs(shifted_ephys[behavior_to_ephys] - behavior_events) <= max_diff_s
    behavior_indices = behavior_indices[mutual & close]
    ephys_indices = behavior_to_ephys[mutual & close]

    order = np.argsort(ephys_indices)
    return ephys_indices[order], behavior_indices[order]


def robust_affine_fit(
    x,
    y,
    outlier_sigma=4.0,
    min_residual_tolerance_s=0.1,
    max_iterations=10,
):
    """Fit y = a*x + b while iteratively rejecting residual outliers."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 3:
        raise ValueError("At least three paired timestamps are required")

    inliers = np.ones(x.size, dtype=bool)
    for _ in range(max_iterations):
        a, b = fit_linear(x[inliers], y[inliers])
        residuals = y - (a * x + b)
        center = np.median(residuals[inliers])
        mad = np.median(np.abs(residuals[inliers] - center))
        robust_sigma = 1.4826 * mad
        limit = max(float(min_residual_tolerance_s), float(outlier_sigma) * robust_sigma)
        updated = inliers & (np.abs(residuals - center) <= limit)
        if updated.sum() < 3:
            raise ValueError("Robust alignment rejected too many event pairs")
        if np.array_equal(updated, inliers):
            break
        inliers = updated

    a, b = fit_linear(x[inliers], y[inliers])
    residuals = y - (a * x + b)
    return a, b, residuals, inliers


def align_behavior_candidate(
    ephys_events,
    behavior_events,
    coarse_bin_size,
    fine_match_max_diff_s,
    outlier_sigma,
    min_residual_tolerance_s,
):
    """Fit one behavior candidate to the ephys sync events."""
    ephys_events = np.asarray(ephys_events, dtype=float)
    behavior_events = np.asarray(behavior_events, dtype=float)
    if behavior_events.size == 0:
        raise ValueError("No bout start times")

    tmax = int(
        np.ceil(max(behavior_events[-1], ephys_events[-1]) / coarse_bin_size)
    ) + 1
    behavior_vector = np.zeros(tmax, dtype=float)
    ephys_vector = np.zeros(tmax, dtype=float)
    behavior_indices = (behavior_events / coarse_bin_size).astype(int)
    ephys_indices = (ephys_events / coarse_bin_size).astype(int)
    behavior_indices = behavior_indices[
        (behavior_indices >= 0) & (behavior_indices < tmax)
    ]
    ephys_indices = ephys_indices[(ephys_indices >= 0) & (ephys_indices < tmax)]
    behavior_vector[behavior_indices] = 1
    ephys_vector[ephys_indices] = 1

    xcorr = correlate_full(behavior_vector, ephys_vector)
    lags = np.arange(-len(ephys_vector) + 1, len(behavior_vector))
    coarse_shift_s = float(lags[np.argmax(xcorr)] * coarse_bin_size)
    ephys_match_indices, behavior_match_indices = match_events_one_to_one(
        ephys_events,
        behavior_events,
        shift_s=coarse_shift_s,
        max_diff_s=fine_match_max_diff_s,
    )
    paired_x_all = ephys_events[ephys_match_indices]
    paired_y_all = behavior_events[behavior_match_indices]
    if len(paired_x_all) < 3:
        raise ValueError("Not enough matched events for fine alignment")

    a, b, residuals_all, inliers = robust_affine_fit(
        paired_x_all,
        paired_y_all,
        outlier_sigma=outlier_sigma,
        min_residual_tolerance_s=min_residual_tolerance_s,
    )
    paired_x = paired_x_all[inliers]
    paired_y = paired_y_all[inliers]
    residuals = residuals_all[inliers]
    absolute_residuals = np.abs(residuals)
    denominator = min(len(ephys_events), len(behavior_events))
    return {
        "a": float(a),
        "b": float(b),
        "paired_x_all": paired_x_all,
        "paired_x": paired_x,
        "paired_y": paired_y,
        "rejected_count": int((~inliers).sum()),
        "match_denominator": int(denominator),
        "match_fraction": float(len(paired_x) / denominator),
        "coarse_shift_s": coarse_shift_s,
        "residual_median_s": float(np.median(absolute_residuals)),
        "residual_p95_s": float(np.percentile(absolute_residuals, 95)),
        "residual_max_s": float(np.max(absolute_residuals)),
    }


def compute_and_save_alignment(
    sess: dict,
    db_path,
    sync_line: int = 6,
    sync_chunk_duration_s: float = 100.0,
    coarse_bin_size: float = 0.1,
    fine_match_max_diff_s: float = 1.0,
    outlier_sigma: float = 4.0,
    min_residual_tolerance_s: float = 0.1,
    min_match_fraction: float = 0.8,
    max_median_abs_residual_s: float = 0.1,
    max_p95_abs_residual_s: float = 0.2,
    fail_on_qc: bool = True,
) -> dict:
    """
    Compute behavior/ephys alignment from LF sync channel and save one file per probe:
    shift/probe00/alignment_affine.json
    """
    session_name = sess["session_name"]
    mouse_ephys = sess["mouse"]
    date = sess["date"]
    base_folder = Path(sess["base_folder"])

    print(f"\nAlignment: {session_name}")

    date_str = f"{date[:4]}-{date[5:7]}-{date[8:10]}"
    db_path = Path(db_path)

    if not db_path.exists():
        raise FileNotFoundError(f"Behavior DB not found: {db_path}")

    df = pd.read_feather(db_path)
    behavior_candidates = df[
        (df["Mouse_ID"] == mouse_ephys) & (df["Date"] == date_str)
    ]

    if len(behavior_candidates) == 0:
        raise ValueError(f"No behavior entry found for {mouse_ephys} / {date_str}")
    print(f"  behavior candidates: {len(behavior_candidates)}")

    alignment_results = {}

    for probe, P in sess["probes"].items():
        tag = f"{session_name} | {probe}"
        rec_folder = Path(P["rec_folder"])

        lf_candidates = sorted(rec_folder.glob("*.lf.cbin"))
        ap_candidates = sorted(rec_folder.glob("*.ap.cbin"))

        if len(lf_candidates) == 0:
            raise FileNotFoundError(f"[{tag}] No LF cbin file found in {rec_folder}")
        if len(ap_candidates) == 0:
            raise FileNotFoundError(f"[{tag}] No AP cbin file found in {rec_folder}")

        lf_cbin_path = lf_candidates[0]
        ap_cbin_path = ap_candidates[0]

        print(f"[{tag}] loading LF sync from {lf_cbin_path.name}")

        sync, fs_lf = load_sync_line(
            lf_cbin_path,
            sync_line=sync_line,
            chunk_duration_s=sync_chunk_duration_s,
        )
        ts_events = detect_sync_events(sync, fs_lf)

        print(f"[{tag}] sync events detected: {len(ts_events)}")

        if len(ts_events) == 0:
            raise ValueError(f"[{tag}] No sync events detected on LF sync channel")

        fitted_candidates = []
        for database_index, candidate_row in behavior_candidates.iterrows():
            candidate_bouts = np.asarray(
                candidate_row["Bout Start Times"], dtype=float
            )
            candidate_version = candidate_row.get("Version", None)
            try:
                fit = align_behavior_candidate(
                    ts_events,
                    candidate_bouts,
                    coarse_bin_size=coarse_bin_size,
                    fine_match_max_diff_s=fine_match_max_diff_s,
                    outlier_sigma=outlier_sigma,
                    min_residual_tolerance_s=min_residual_tolerance_s,
                )
            except Exception as error:
                print(
                    f"[{tag}] behavior candidate index={database_index}, "
                    f"version={candidate_version}: rejected ({error})"
                )
                continue
            residuals_ok = (
                fit["residual_median_s"] <= max_median_abs_residual_s
                and fit["residual_p95_s"] <= max_p95_abs_residual_s
            )
            fit["selection_score"] = (
                int(residuals_ok),
                fit["match_fraction"],
                -fit["residual_p95_s"],
                -fit["residual_median_s"],
            )
            fitted_candidates.append((database_index, candidate_row, fit))
            print(
                f"[{tag}] behavior candidate index={database_index}, "
                f"version={candidate_version} | "
                f"matches={len(fit['paired_x'])}/{fit['match_denominator']} "
                f"({fit['match_fraction']:.1%}) | "
                f"median={fit['residual_median_s'] * 1e3:.3f} ms | "
                f"p95={fit['residual_p95_s'] * 1e3:.3f} ms"
            )

        if not fitted_candidates:
            raise ValueError(f"[{tag}] No behavior candidate could be aligned")

        database_index, row, fit = max(
            fitted_candidates, key=lambda item: item[2]["selection_score"]
        )
        behavior_version = row.get("Version", None)
        if isinstance(behavior_version, np.generic):
            behavior_version = behavior_version.item()
        bout_starts = np.asarray(row["Bout Start Times"], dtype=float)
        lick_rewarded = flatten_array_of_arrays(row["Times Rewarded Licks"])
        lick_nonrewarded = flatten_array_of_arrays(row["Times Non Rewarded Licks"])
        lick_invalid = flatten_array_of_arrays(row["Times Invalid Licks"])
        lick_arrays = [
            values
            for values in (lick_rewarded, lick_nonrewarded, lick_invalid)
            if len(values) > 0
        ]
        lick_times = (
            np.sort(np.concatenate(lick_arrays)) if lick_arrays else np.array([])
        )
        sess["behavior"] = {
            "bout_starts": bout_starts,
            "lick_rewarded": lick_rewarded,
            "lick_nonrewarded": lick_nonrewarded,
            "lick_invalid": lick_invalid,
            "lick_times": lick_times,
            "date_str": date_str,
            "database_index": int(database_index),
            "version": behavior_version,
        }
        a = fit["a"]
        b = fit["b"]
        paired_x_all = fit["paired_x_all"]
        paired_x = fit["paired_x"]
        paired_y = fit["paired_y"]
        rejected_count = fit["rejected_count"]
        match_denominator = fit["match_denominator"]
        match_fraction = fit["match_fraction"]
        best_lag = fit["coarse_shift_s"]
        residual_median_s = fit["residual_median_s"]
        residual_p95_s = fit["residual_p95_s"]
        residual_max_s = fit["residual_max_s"]
        print(
            f"[{tag}] selected behavior index={database_index}, "
            f"version={behavior_version}, bouts={len(bout_starts)}"
        )
        qc_reasons = []
        if match_fraction < min_match_fraction:
            qc_reasons.append(
                f"match_fraction={match_fraction:.3f} < {min_match_fraction:.3f}"
            )
        if residual_median_s > max_median_abs_residual_s:
            qc_reasons.append(
                f"median_abs_residual_s={residual_median_s:.6f} "
                f"> {max_median_abs_residual_s:.6f}"
            )
        if residual_p95_s > max_p95_abs_residual_s:
            qc_reasons.append(
                f"p95_abs_residual_s={residual_p95_s:.6f} "
                f"> {max_p95_abs_residual_s:.6f}"
            )
        qc_pass = len(qc_reasons) == 0

        print(
            f"[{tag}] ALIGNMENT {'PASS' if qc_pass else 'FAIL'} | "
            f"matches={len(paired_x)}/{match_denominator} "
            f"({match_fraction:.1%}) | median={residual_median_s * 1e3:.3f} ms | "
            f"p95={residual_p95_s * 1e3:.3f} ms | "
            f"drift={(a - 1.0) * 1e6:+.2f} ppm"
        )
        if qc_reasons:
            print(f"[{tag}] QC reasons: {'; '.join(qc_reasons)}")

        probe_shift_folder = base_folder / "shift" / probe
        probe_shift_folder.mkdir(parents=True, exist_ok=True)

        alignment_path = probe_shift_folder / "alignment_affine.json"
        alignment_data = {
            "session_name": session_name,
            "mouse": mouse_ephys,
            "date": date,
            "probe": probe,
            "behavior_database_index": int(database_index),
            "behavior_version": behavior_version,
            "behavior_candidate_count": int(len(behavior_candidates)),
            "a": float(a),
            "b": float(b),
            "drift_ppm": float((a - 1.0) * 1e6),
            "n_ephys_events": int(len(ts_events)),
            "n_behavior_events": int(len(bout_starts)),
            "n_candidate_matches": int(len(paired_x_all)),
            "n_matched_events": int(len(paired_x)),
            "n_rejected_matches": rejected_count,
            "match_fraction": match_fraction,
            "coarse_shift_s": float(best_lag),
            "residual_median_abs_s": residual_median_s,
            "residual_p95_abs_s": residual_p95_s,
            "residual_max_abs_s": residual_max_s,
            "qc_pass": qc_pass,
            "qc_reasons": qc_reasons,
            "sync_line": int(sync_line),
            "lf_cbin_file": str(lf_cbin_path),
            "ap_cbin_file": str(ap_cbin_path),
            "fs_lf": float(fs_lf),
        }

        temporary_alignment_path = alignment_path.with_suffix(".json.tmp")
        with open(temporary_alignment_path, "w", encoding="utf-8") as f:
            json.dump(alignment_data, f, indent=2)
        temporary_alignment_path.replace(alignment_path)

        alignment_results[probe] = {
            "a": float(a),
            "b": float(b),
            "n_matched_events": int(len(paired_x)),
            "coarse_shift_s": float(best_lag),
            "qc_pass": qc_pass,
            "residual_p95_abs_s": residual_p95_s,
            "alignment_path": str(alignment_path),
        }

        if not qc_pass and fail_on_qc:
            raise ValueError(f"[{tag}] Alignment QC failed: {'; '.join(qc_reasons)}")

    sess["alignment"] = alignment_results
    return sess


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
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))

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
    chunk_size: int = 1_000_000,
    good_only: bool = False,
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
                chunk_size=chunk_size,
                good_only=good_only,
                bombcell_labels_path=(
                    Path(paths["bombcell_folder"]) / "bombcell_labels.csv"
                ),
                overwrite=overwrite,
            )
            summaries[probe] = summary
            print(
                f"[{tag}] done | {summary['n_spikes']:,} spikes | "
                f"filter={summary['unit_filter']} | "
                f"{summary['compression_ratio']:.2f}x | "
                f"max error {summary['max_timing_error_us']:.3f} us"
            )
        except Exception as exc:
            if stop_on_error:
                raise
            print(f"[{tag}] failed: {exc}")

    return sess
