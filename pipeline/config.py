import os

# These limits must be set before importing SpikeInterface/NumPy so that
# spawned analyzer workers inherit valid thread counts.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Keep tqdm progress bars readable in PowerShell, including in spawned workers.
os.environ.setdefault("TQDM_NCOLS", "100")
os.environ.setdefault("TQDM_MININTERVAL", "2")

from pathlib import Path
from spikeinterface.sorters import get_default_sorter_params
from spikeinterface.curation import bombcell_get_default_thresholds

DATA_ROOT = Path("F:/coregistration_db")
DB_PATH = Path("F:/coregistration_db/full_db_all_rigs.feather")

# Dataset selection. Mice and dates are processed in the order listed here.
# Dates use the YYYY_MM_DD format used in session names.
SESSIONS_BY_MOUSE = {
    "VF087": [
        "2026_07_17",
    ],
}
SESSION_LIST = [
    f"{mouse_id}_{session_date}"
    for mouse_id, session_dates in SESSIONS_BY_MOUSE.items()
    for session_date in session_dates
]

# Completed Kilosort outputs to reuse, identified per session and probe.
RESUME_AFTER_KILOSORT = set()
# Completed analyzers to reuse. Missing IBL metrics are appended at export time.
RESUME_AFTER_ANALYZER = set()

KS_PARAMS = get_default_sorter_params("kilosort4")

# Kilosort 4 preprocessing and spike-sorting options.
# Set nblocks=0 if drift was already corrected upstream; use 1 for rigid drift
# correction or a larger value for non-rigid correction along the probe.
KS_PARAMS.update(
    {
        "highpass_cutoff": 300,
        "do_CAR": False,
        "whitening_range": 32,
        "nblocks": 3,
        "binning_depth": 5,
        "drift_smoothing": [0.5, 0.5, 0.5],
        "Th_universal": 8,
        "Th_learned": 7,
        "batch_size": 60000,
        "n_jobs": 2,
        "chunk_duration": "1s",
    }
)

# Bombcell unit-quality thresholds. A unit must pass every enabled MUA
# threshold to be labeled "good". Set a bound to None to disable that bound.
BOMBCELL_THRESHOLDS = bombcell_get_default_thresholds()
BOMBCELL_THRESHOLDS["mua"].update(
    {
        "amplitude_median": {"greater": 30, "less": None, "abs": True},  # uV
        "snr": {"greater": 5, "less": None},
        "amplitude_cutoff": {"greater": None, "less": 0.2},
        "num_spikes": {"greater": 300, "less": None},
        "rp_contamination": {"greater": None, "less": 0.1},
        "presence_ratio": {"greater": 0.5, "less": None},
        "drift_ptp": {"greater": None, "less": 100},  # um
    }
)

# Keep raw files for the first full run in the new environment. Remove them
# only after the compressed recordings and all outputs have been verified.
COMPRESS_KEEP_ORIGINAL = True
KS_REMOVE_EXISTING_FOLDER = True

# Materialize the SpikeInterface preprocessing once per probe, reuse it for
# Kilosort/analyzer/export, then remove it only after the full probe succeeds.
USE_PREPROCESSED_CACHE = True
REMOVE_PREPROCESSED_CACHE_AFTER_SUCCESS = True
PREPROCESSED_CACHE_N_JOBS = 2
PREPROCESSED_CACHE_CHUNK_DURATION = "1s"

ANALYZER_N_JOBS = 2
ANALYZER_CHUNK_DURATION = "1s"

EXPORT_N_JOBS = 2
EXPORT_CHUNK_DURATION = "1s"

# Behavior/ephys alignment. SYNC_LINE is the zero-based digital line in the
# SpikeGLX sync word (line 6 for the current rig).
ALIGNMENT_PARAMS = {
    "sync_line": 6,
    "sync_chunk_duration_s": 100.0,
    "coarse_bin_size": 0.1,
    "fine_match_max_diff_s": 1.0,
    "outlier_sigma": 4.0,
    "min_residual_tolerance_s": 0.1,
    "min_match_fraction": 0.8,
    "max_median_abs_residual_s": 0.1,
    "max_p95_abs_residual_s": 0.2,
    "fail_on_qc": True,
}
