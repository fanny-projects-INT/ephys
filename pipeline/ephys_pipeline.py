import argparse

from config import (
    DATA_ROOT,
    DB_PATH,
    SESSION_LIST,
    RESUME_AFTER_KILOSORT,
    RESUME_AFTER_ANALYZER,
    KS_PARAMS,
    BOMBCELL_THRESHOLDS,
    COMPRESS_KEEP_ORIGINAL,
    KS_REMOVE_EXISTING_FOLDER,
    USE_PREPROCESSED_CACHE,
    REMOVE_PREPROCESSED_CACHE_AFTER_SUCCESS,
    PREPROCESSED_CACHE_N_JOBS,
    PREPROCESSED_CACHE_CHUNK_DURATION,
    ANALYZER_N_JOBS,
    ANALYZER_CHUNK_DURATION,
    EXPORT_N_JOBS,
    EXPORT_CHUNK_DURATION,
    ALIGNMENT_PARAMS,
)
from spikeinterface.core import load

from utils import (
    build_paths,
    compress_recordings,
    load_recordings,
    preprocess_recordings,
    cache_preprocessed_recordings,
    remove_preprocessed_cache,
    run_kilosort4,
    build_sorting_analyzers,
    run_bombcell,
    export_alf,
    compute_and_save_alignment,
)


def parse_args():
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
        help="Complete required IBL metrics and export existing analyzers to ALF",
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
    return parser.parse_args()


def select_probes(sess, requested_probes):
    if not requested_probes:
        return
    missing = sorted(set(requested_probes) - set(sess["probes"]))
    if missing:
        raise ValueError(
            f"[{sess['session_name']}] Requested probe(s) not found: {', '.join(missing)}"
        )
    sess["probes"] = {
        probe: paths
        for probe, paths in sess["probes"].items()
        if probe in requested_probes
    }
    sess["present_probes"] = list(sess["probes"])


def load_existing_sortings(sess, probes):
    sess.setdefault("sortings", {})
    for probe in probes:
        paths = sess["probes"][probe]
        sorting_json = paths["sorting_json"]
        if not sorting_json.is_file():
            raise FileNotFoundError(
                f"[{sess['session_name']} | {probe}] Missing Kilosort output: {sorting_json}"
            )
        sess["sortings"][probe] = load(
            sorting_json,
            base_folder=sorting_json.parent,
        )


def process_single_probe(sess, probe, args):
    """Run one probe through the full pipeline before starting the next one."""
    compress_recordings(
        sess,
        keep_original=COMPRESS_KEEP_ORIGINAL,
    )

    load_recordings(sess)
    preprocess_recordings(sess)

    if USE_PREPROCESSED_CACHE:
        cache_preprocessed_recordings(
            sess,
            n_jobs=PREPROCESSED_CACHE_N_JOBS,
            chunk_duration=PREPROCESSED_CACHE_CHUNK_DURATION,
        )

    completed = False
    try:
        if args.analyzer_only:
            load_existing_sortings(sess, [probe])
        elif (sess["session_name"], probe) in RESUME_AFTER_KILOSORT:
            print(f"Recovery run: reusing completed Kilosort output for {probe}")
            load_existing_sortings(sess, [probe])
        else:
            run_kilosort4(
                sess,
                params=KS_PARAMS,
                remove_existing_folder=KS_REMOVE_EXISTING_FOLDER,
                probes=[probe],
            )
            if probe not in sess.get("sortings", {}):
                error = sess.get("error_sorting", {}).get(probe, "unknown error")
                raise RuntimeError(f"[{sess['session_name']} | {probe}] Kilosort failed: {error}")

        resume_analyzer = (
            not args.analyzer_only
            and (sess["session_name"], probe) in RESUME_AFTER_ANALYZER
        )
        if resume_analyzer:
            print(f"Recovery run: reusing completed analyzer for {probe}")
            sess["analyzer_folders"] = {
                probe: sess["probes"][probe]["analyzer_folder"]
            }
        else:
            build_sorting_analyzers(
                sess,
                stop_on_error=True,
                n_jobs=ANALYZER_N_JOBS,
                chunk_duration=ANALYZER_CHUNK_DURATION,
                thresholds=BOMBCELL_THRESHOLDS,
                probes_to_process=[probe],
            )

        if args.analyzer_only:
            completed = True
            return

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
        )

        compute_and_save_alignment(
            sess,
            db_path=DB_PATH,
            **ALIGNMENT_PARAMS,
        )
        completed = True
    finally:
        if USE_PREPROCESSED_CACHE and REMOVE_PREPROCESSED_CACHE_AFTER_SUCCESS:
            if completed:
                remove_preprocessed_cache(sess, probe)
            elif probe in sess.get("preprocessed_cache_folders", {}):
                print(
                    f"[{sess['session_name']} | {probe}] pipeline incomplete; "
                    "temporary cache kept"
                )


def main():
    args = parse_args()
    selected_sessions = SESSION_LIST
    if args.session:
        unknown_sessions = sorted(set(args.session) - set(SESSION_LIST))
        if unknown_sessions:
            raise ValueError(
                "Session(s) not present in config: " + ", ".join(unknown_sessions)
            )
        selected_sessions = [name for name in SESSION_LIST if name in args.session]
    sessions = [
        build_paths(session_name, data_root=DATA_ROOT)
        for session_name in selected_sessions
    ]

    for sess in sessions:
        select_probes(sess, args.probe)
        print("\n" + "=" * 80)
        print(f"SESSION: {sess['session_name']}")
        print("=" * 80)

        if args.alignment_only:
            compute_and_save_alignment(
                sess,
                db_path=DB_PATH,
                **ALIGNMENT_PARAMS,
            )
            continue

        if args.export_only:
            sess["analyzer_folders"] = {
                probe: paths["analyzer_folder"]
                for probe, paths in sess["probes"].items()
            }
            export_alf(
                sess,
                stop_on_error=True,
                n_jobs=EXPORT_N_JOBS,
                chunk_duration=EXPORT_CHUNK_DURATION,
            )
            continue

        selected_probes = list(sess["probes"])
        for probe in selected_probes:
            probe_sess = build_paths(sess["session_name"], data_root=DATA_ROOT)
            select_probes(probe_sess, [probe])
            print("\n" + "-" * 80)
            print(f"PROBE: {probe} (complete pipeline before next probe)")
            print("-" * 80)
            process_single_probe(probe_sess, probe, args)


if __name__ == "__main__":
    main()
