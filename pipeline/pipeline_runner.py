import argparse

from config import (
    DATA_ROOT,
    DB_PATH,
    LEGACY_DATA_ROOT,
    MIGRATE_LEGACY_RECORDINGS,
    LEGACY_HISTOLOGY_EXCLUDED_MICE,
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
    SPIKEPACK_OVERWRITE,
    ALIGNMENT_PARAMS,
)
from utils import (
    migrate_legacy_recordings,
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
)
from spikepack_trial import compress_session_spikes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuropixels processing pipeline")
    parser.add_argument(
        "--convert-legacy",
        action="store_true",
        help=argparse.SUPPRESS,
    )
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
        help="Only process this configured session; repeat the option to select several",
    )
    args = parser.parse_args()

    preprocessing_signature = get_preprocessing_signature(
        DREDGE_PRESET,
        DREDGE_INTERPOLATION_KWARGS,
    )

    selected_sessions = SESSION_LIST
    if args.session:
        unknown_sessions = sorted(set(args.session) - set(SESSION_LIST))
        if unknown_sessions:
            raise ValueError(
                "Session(s) not present in config: " + ", ".join(unknown_sessions)
            )
        selected_sessions = [name for name in SESSION_LIST if name in args.session]

    for session_name in selected_sessions:
        if (
            args.convert_legacy
            and MIGRATE_LEGACY_RECORDINGS
            and LEGACY_DATA_ROOT is not None
            and not (args.alignment_only or args.analyzer_only or args.export_only)
        ):
            migrate_legacy_recordings(
                session_name,
                legacy_data_root=LEGACY_DATA_ROOT,
                data_root=DATA_ROOT,
            )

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
                histology_source_root=(
                    LEGACY_DATA_ROOT
                    if args.convert_legacy
                    and session["mouse"] not in LEGACY_HISTOLOGY_EXCLUDED_MICE
                    else None
                ),
            )
            if SPIKEPACK_ENABLED:
                compress_session_spikes(
                    session,
                    quantization_us=SPIKEPACK_QUANTIZATION_US,
                    overwrite=SPIKEPACK_OVERWRITE,
                    stop_on_error=True,
                )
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
                # 3. Interpolate bad channels and apply global median reference,
                #    then derive a temporary 300 Hz high-pass view for DREDge.
                prepare_recordings_for_dredge(sess)

                # 4. Estimate non-rigid motion with the fast DREDge AP preset,
                #    before whitening, then interpolate it on the broadband branch.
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
                histology_source_root=(
                    LEGACY_DATA_ROOT
                    if args.convert_legacy
                    and sess["mouse"] not in LEGACY_HISTOLOGY_EXCLUDED_MICE
                    else None
                ),
            )

            # 9. Compress exported spike times/labels outside the ALF folder and
            #    validate timing fidelity plus exact cluster-ID reconstruction.
            if SPIKEPACK_ENABLED:
                compress_session_spikes(
                    sess,
                    quantization_us=SPIKEPACK_QUANTIZATION_US,
                    overwrite=SPIKEPACK_OVERWRITE,
                    stop_on_error=True,
                )

            # 10. Behavior/ephys alignment.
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
