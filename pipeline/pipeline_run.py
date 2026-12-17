import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

if __name__ == "__main__":
    print("Loading pipeline and dependencies...", flush=True)

from config import (
    DATA_ROOT,
    DB_PATH,
    NAS_DATA_ROOT,
    NAS_RESULTS_ROOT,
    SESSION_LIST,
    RESUME_AFTER_KILOSORT,
    RESUME_AFTER_ANALYZER,
    KS_PARAMS,
    DREDGE_PRESET,
    DREDGE_OVERWRITE,
    DREDGE_N_JOBS,
    DREDGE_CHUNK_DURATION,
    DREDGE_INTERPOLATION_KWARGS,
    BOMBCELL_THRESHOLDS,
    COMPRESS_KEEP_ORIGINAL,
    KS_REMOVE_EXISTING_FOLDER,
    REMOVE_PREPROCESSED_AFTER_SUCCESS,
    PREPROCESSED_CACHE_N_JOBS,
    PREPROCESSED_CACHE_CHUNK_DURATION,
    ANALYZER_N_JOBS,
    ANALYZER_CHUNK_DURATION,
    EXPORT_N_JOBS,
    EXPORT_CHUNK_DURATION,
    SPIKEPACK_ENABLED,
    SPIKEPACK_QUANTIZATION_US,
    SPIKEPACK_ZARR_CHUNK_SIZE,
    SPIKEPACK_GOOD_ONLY,
    SPIKEPACK_OVERWRITE,
    ALIGNMENT_PARAMS,
)
from alignment_gui_yaml import write_session_yaml_safely
from pipeline_utils import (
    build_paths,
    compress_recordings,
    load_recordings,
    prepare_recordings_for_dredge,
    estimate_dredge_motion,
    apply_dredge_motion,
    get_preprocessing_signature,
    load_preprocessed_recordings,
    materialize_preprocessed_recordings,
    remove_preprocessed_recording,
    run_kilosort4,
    load_existing_sortings,
    build_sorting_analyzers,
    run_bombcell,
    export_alf,
    compute_and_save_alignment,
    compress_session_spikes,
)

RESULT_DIRS = ("alf", "spikepack", "ks", "sorting_analyzer", "bombcell", "motion", "shift")


def _digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _copy_verified(source: Path, destination: Path, *, show_progress: bool = False) -> None:
    if destination.is_file() and destination.stat().st_size == source.stat().st_size:
        if _digest(destination) == _digest(source):
            if show_progress:
                print(f"  Already copied: {source.name}", flush=True)
            return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".copying")
    if temporary.exists():
        temporary.unlink()
    total = source.stat().st_size
    if show_progress:
        print(f"  Copying {source.name} ({total / 2**30:.1f} GiB)", flush=True)
    copied = 0
    next_report = 512 * 1024 * 1024
    with source.open("rb") as src, temporary.open("wb") as dst:
        for chunk in iter(lambda: src.read(16 * 1024 * 1024), b""):
            dst.write(chunk)
            copied += len(chunk)
            if show_progress and copied >= next_report:
                print(f"    {copied / 2**30:.1f}/{total / 2**30:.1f} GiB", flush=True)
                next_report += 512 * 1024 * 1024
    if temporary.stat().st_size != source.stat().st_size or _digest(temporary) != _digest(source):
        raise IOError(f"Copy verification failed: {source} -> {temporary}")
    os.replace(temporary, destination)


def _session(root: Path, name: str) -> Path:
    mouse, date = name.split("_", 1)
    return root / mouse / date


def stage_recordings(name: str, nas_root: Path, local_root: Path) -> None:
    print(f"[{name}] Checking recordings on NAS...", flush=True)
    source_session = _session(nas_root, name)
    source = next((p for p in (source_session / "rec", source_session / "Rec") if p.is_dir()), None)
    if source is None:
        raise FileNotFoundError(f"NAS recording folder missing: {source_session / 'rec'}")
    destination = _session(local_root, name) / "rec"
    files = [p for p in source.rglob("*") if p.is_file()]
    if not files:
        raise FileNotFoundError(f"No recording files in {source}")
    destination.mkdir(parents=True, exist_ok=True)
    bytes_needed = sum(
        path.stat().st_size
        for path in files
        if not (destination / path.relative_to(source)).is_file()
    )
    free = shutil.disk_usage(destination).free
    if bytes_needed > free:
        raise OSError(
            f"[{name}] Not enough local space: {bytes_needed / 2**30:.1f} GiB "
            f"needed, {free / 2**30:.1f} GiB free on {local_root}"
        )
    for path in files:
        target = destination / path.relative_to(source)
        if path.name.endswith((".ap.bin", ".lf.bin")):
            if target.with_suffix(".cbin").is_file() and target.with_suffix(".ch").is_file():
                continue
            if path.with_suffix(".cbin").is_file() and path.with_suffix(".ch").is_file():
                continue
        _copy_verified(path, target, show_progress=True)
    print(f"[{name}] NAS recordings staged on {local_root}", flush=True)


def publish_results(name: str, local_root: Path, nas_root: Path) -> None:
    print(f"[{name}] Publishing results to NAS...", flush=True)
    source = _session(local_root, name)
    destination = _session(nas_root, name)
    files = []
    for folder_name in RESULT_DIRS:
        folder = source / folder_name
        if folder.is_dir():
            files.extend(path for path in folder.rglob("*") if path.is_file())
    shift_file = source / "shift.txt"
    if shift_file.is_file():
        files.append(shift_file)
    if not files:
        raise FileNotFoundError(f"No results to publish in {source}")
    for path in files:
        _copy_verified(path, destination / path.relative_to(source))
    print(f"[{name}] {len(files)} result files verified on NAS: {destination}")
    # Session YAML for the IBL alignment GUI, next to the histology in coregistration_db.
    write_session_yaml_safely(_session(NAS_DATA_ROOT, name))


def _raw_matches_compression(raw: Path, ch_file: Path, meta_file: Path) -> bool:
    """True when the .ch was made from exactly this raw file (SHA1 check)."""
    with ch_file.open("r", encoding="utf-8") as stream:
        compressed_sha1 = json.load(stream).get("sha1_uncompressed")
    if not compressed_sha1:
        return False
    acquisition_sha1 = None
    for line in meta_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("fileSHA1="):
            acquisition_sha1 = line.split("=", 1)[1].strip()
            break
    if acquisition_sha1 is None:
        # No acquisition hash in the metadata: hash the raw file itself.
        digest = hashlib.sha1()
        with raw.open("rb") as stream:
            for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                digest.update(chunk)
        acquisition_sha1 = digest.hexdigest()
    return compressed_sha1.upper() == acquisition_sha1.upper()


def publish_recordings(name: str, local_root: Path, nas_root: Path) -> None:
    """Send the locally compressed recordings to the NAS, then drop the NAS raw .bin.

    Each .cbin/.ch/.meta is copied with a SHA-256 check against the local file.
    The NAS .bin is deleted only once its compressed copy is on the NAS and the
    .ch records the same uncompressed SHA1 as the acquisition metadata.
    """
    source = _session(local_root, name) / "rec"
    nas_session = _session(nas_root, name)
    destination = next(
        (p for p in (nas_session / "rec", nas_session / "Rec") if p.is_dir()),
        nas_session / "rec",
    )
    cbins = sorted(source.rglob("*.cbin")) if source.is_dir() else []
    if not cbins:
        print(f"[{name}] No local compressed recording to publish", flush=True)
        return
    print(f"[{name}] Publishing compressed recordings to NAS...", flush=True)
    for cbin in cbins:
        relative = cbin.relative_to(source)
        for companion in (cbin, cbin.with_suffix(".ch"), cbin.with_suffix(".meta")):
            if not companion.is_file():
                raise FileNotFoundError(f"Missing compressed recording file: {companion}")
            _copy_verified(companion, destination / companion.relative_to(source), show_progress=True)
        nas_cbin = destination / relative
        raw = nas_cbin.with_suffix(".bin")
        if raw.is_file():
            if not _raw_matches_compression(raw, nas_cbin.with_suffix(".ch"), nas_cbin.with_suffix(".meta")):
                raise RuntimeError(f"Compressed copy does not match NAS raw file, keeping it: {raw}")
            raw.unlink()
            print(f"[{name}] Removed NAS raw file now stored compressed: {raw.name}", flush=True)
    print(f"[{name}] Compressed recordings verified on NAS: {destination}", flush=True)


def remove_local_recordings(name: str, local_root: Path) -> None:
    """Free the staged raw data only after every result file was published."""
    root = Path(local_root).resolve()
    session = _session(root, name).resolve()
    if (session / "rec").is_symlink():
        raise ValueError(f"Refusing to remove a linked recording folder: {session / 'rec'}")
    rec = (session / "rec").resolve()
    if not session.is_relative_to(root) or not rec.is_relative_to(session):
        raise ValueError(f"Refusing to remove recordings outside {root}: {rec}")
    if rec.exists():
        shutil.rmtree(rec)
        print(f"[{name}] Removed local recording copy: {rec}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuropixels processing pipeline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--alignment-only",
        action="store_true",
        help="Only recompute behavior/ephys alignment for configured sessions",
    )
    mode.add_argument(
        "--analyzer-only",
        action="store_true",
        help="Build analyzers from existing Kilosort outputs, without rerunning Kilosort",
    )
    mode.add_argument(
        "--export-only",
        action="store_true",
        help="Validate current analyzers and export them to ALF",
    )
    parser.add_argument(
        "--probe",
        action="append",
        choices=("probe00", "probe01"),
        help="Only process this probe; repeat the option to select both probes",
    )
    parser.add_argument(
        "--session",
        action="append",
        help="Process a session named MOUSE_YYYY_MM_DD; repeat to select several",
    )
    parser.add_argument(
        "--skip-alignment",
        action="store_true",
        help="Skip behavior/ephys alignment when the session is absent from the behavior database",
    )
    args = parser.parse_args()
    if args.skip_alignment and args.alignment_only:
        parser.error("--skip-alignment cannot be combined with --alignment-only")

    preprocessing_signature = get_preprocessing_signature(
        DREDGE_PRESET,
        DREDGE_INTERPOLATION_KWARGS,
    )

    selected_sessions = SESSION_LIST
    if args.session:
        selected_sessions = list(dict.fromkeys(args.session))
        for name in selected_sessions:
            if not re.fullmatch(r"[^_/\\]+_\d{4}_\d{2}_\d{2}", name):
                parser.error(f"Invalid session name: {name}; expected MOUSE_YYYY_MM_DD")

    for session_name in selected_sessions:
        stage_recordings(session_name, NAS_DATA_ROOT, DATA_ROOT)

        session = build_paths(session_name, data_root=DATA_ROOT)

        if args.probe:
            missing_probes = sorted(set(args.probe) - set(session["probes"]))
            if missing_probes:
                raise ValueError(
                    f"[{session_name}] Requested probe(s) not found: "
                    + ", ".join(missing_probes)
                )
            session["probes"] = {
                probe: paths
                for probe, paths in session["probes"].items()
                if probe in args.probe
            }

        print("\n" + "=" * 80)
        print(f"SESSION: {session_name}")
        print("=" * 80)

        if args.alignment_only:
            compute_and_save_alignment(
                session,
                db_path=DB_PATH,
                **ALIGNMENT_PARAMS,
            )
            publish_results(session_name, DATA_ROOT, NAS_RESULTS_ROOT)
            continue

        if args.export_only:
            session["analyzer_folders"] = {
                probe: paths["analyzer_folder"]
                for probe, paths in session["probes"].items()
            }
            export_alf(
                session,
                stop_on_error=True,
                n_jobs=EXPORT_N_JOBS,
                chunk_duration=EXPORT_CHUNK_DURATION,
                histology_source_root=NAS_DATA_ROOT,
            )
            if SPIKEPACK_ENABLED:
                compress_session_spikes(
                    session,
                    quantization_us=SPIKEPACK_QUANTIZATION_US,
                    chunk_size=SPIKEPACK_ZARR_CHUNK_SIZE,
                    good_only=SPIKEPACK_GOOD_ONLY,
                    overwrite=SPIKEPACK_OVERWRITE,
                    stop_on_error=True,
                )
            publish_results(session_name, DATA_ROOT, NAS_RESULTS_ROOT)
            continue

        # Each probe completes this entire linear pipeline before the next one.
        for probe in list(session["probes"]):
            sess = build_paths(session_name, data_root=DATA_ROOT)
            sess["probes"] = {probe: sess["probes"][probe]}
            sess["present_probes"] = [probe]

            print("\n" + "-" * 80)
            print(f"PROBE: {probe} (complete pipeline before next probe)")
            print("-" * 80)

            # 1. Compress and load the AP recording.
            compress_recordings(sess, keep_original=COMPRESS_KEEP_ORIGINAL)
            load_recordings(sess)

            cache_is_current = load_preprocessed_recordings(
                sess,
                preprocessing_signature,
            )
            if not cache_is_current:
                # 2. Phase correction and bad-channel detection.
                # 3. Band-pass 300-6000 Hz, interpolate bad channels and apply
                #    global median reference: one filtered signal for every step.
                prepare_recordings_for_dredge(sess)

                # 4. Estimate non-rigid motion with the fast DREDge AP preset,
                #    before whitening, then interpolate it on the same filtered signal.
                estimate_dredge_motion(
                    sess,
                    preset=DREDGE_PRESET,
                    overwrite=DREDGE_OVERWRITE,
                    n_jobs=DREDGE_N_JOBS,
                    chunk_duration=DREDGE_CHUNK_DURATION,
                )
                apply_dredge_motion(
                    sess,
                    interpolation_kwargs=DREDGE_INTERPOLATION_KWARGS,
                )

                # 5. Persist the corrected signal. Future runs load it directly
                #    and skip every preprocessing and DREDge step above.
                materialize_preprocessed_recordings(
                    sess,
                    preprocessing_signature=preprocessing_signature,
                    n_jobs=PREPROCESSED_CACHE_N_JOBS,
                    chunk_duration=PREPROCESSED_CACHE_CHUNK_DURATION,
                )

            if args.analyzer_only:
                load_existing_sortings(sess, probes=[probe])
            elif (session_name, probe) in RESUME_AFTER_KILOSORT:
                print(f"Recovery run: reusing completed Kilosort output for {probe}")
                load_existing_sortings(sess, probes=[probe])
            else:
                # 6. Kilosort: high-pass -> whitening -> detection/sorting.
                run_kilosort4(
                    sess,
                    params=KS_PARAMS,
                    remove_existing_folder=KS_REMOVE_EXISTING_FOLDER,
                    probes=[probe],
                )
                if probe not in sess.get("sortings", {}):
                    error = sess.get("error_sorting", {}).get(probe, "unknown error")
                    raise RuntimeError(f"[{session_name} | {probe}] Kilosort failed: {error}")

            resume_analyzer = (
                not args.analyzer_only
                and (session_name, probe) in RESUME_AFTER_ANALYZER
            )
            if resume_analyzer:
                print(f"Recovery run: reusing completed analyzer for {probe}")
                sess["analyzer_folders"] = {
                    probe: sess["probes"][probe]["analyzer_folder"]
                }
            else:
                # 7. Waveforms, templates, amplitudes and quality metrics.
                build_sorting_analyzers(
                    sess,
                    stop_on_error=True,
                    n_jobs=ANALYZER_N_JOBS,
                    chunk_duration=ANALYZER_CHUNK_DURATION,
                    thresholds=BOMBCELL_THRESHOLDS,
                    probes_to_process=[probe],
                )

            if args.analyzer_only:
                if REMOVE_PREPROCESSED_AFTER_SUCCESS:
                    remove_preprocessed_recording(sess, probe)
                continue

            # 8. Bombcell classification and ALF export.
            run_bombcell(
                sess,
                stop_on_error=True,
                thresholds=BOMBCELL_THRESHOLDS,
            )
            export_alf(
                sess,
                stop_on_error=True,
                n_jobs=EXPORT_N_JOBS,
                chunk_duration=EXPORT_CHUNK_DURATION,
                histology_source_root=NAS_DATA_ROOT,
            )

            # 9. Compress exported spike times/labels outside the ALF folder and
            #    validate timing fidelity plus exact cluster-ID reconstruction.
            if SPIKEPACK_ENABLED:
                compress_session_spikes(
                    sess,
                    quantization_us=SPIKEPACK_QUANTIZATION_US,
                    chunk_size=SPIKEPACK_ZARR_CHUNK_SIZE,
                    good_only=SPIKEPACK_GOOD_ONLY,
                    overwrite=SPIKEPACK_OVERWRITE,
                    stop_on_error=True,
                )

            # 10. Behavior/ephys alignment.
            if not args.skip_alignment:
                compute_and_save_alignment(
                    sess,
                    db_path=DB_PATH,
                    **ALIGNMENT_PARAMS,
                )

            # 11. The large corrected signal is only a working file. Once all
            #     final outputs exist, keep the analyzer recordingless and free
            #     the preprocessed disk space.
            if REMOVE_PREPROCESSED_AFTER_SUCCESS:
                remove_preprocessed_recording(sess, probe)
        publish_results(session_name, DATA_ROOT, NAS_RESULTS_ROOT)
        if not args.analyzer_only:
            publish_recordings(session_name, DATA_ROOT, NAS_DATA_ROOT)
            remove_local_recordings(session_name, DATA_ROOT)
