import os
from pathlib import Path

# These limits must be set before importing SpikeInterface/NumPy so that
# spawned analyzer workers inherit valid thread counts.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent / ".numba_cache"))

# Keep tqdm progress bars readable in PowerShell, including in spawned workers.
os.environ.setdefault("TQDM_NCOLS", "100")
os.environ.setdefault("TQDM_MININTERVAL", "2")

from spikeinterface.sorters import get_default_sorter_params
from spikeinterface.curation import bombcell_get_default_thresholds

DATA_ROOT = Path("D:/coregistration_db")
# Recordings (rec/) and histology (alf/<probe>/channel_locations.json, ...) are read here.
NAS_DATA_ROOT = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db")
# Every result (alf, spikepack, ks, sorting_analyzer, bombcell, motion, shift) is written here.
NAS_RESULTS_ROOT = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\ephys")
DB_PATH = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather")
# Dataset selection. Mice and dates are processed in the order listed here.
# Dates use the YYYY_MM_DD format used in session names.
# Rerun with the 300-6000 Hz filter before DREDge (results processed between
# 17 Sep and 9 Dec 2026 had analyzer outputs computed on the unfiltered signal).
# VF074 2026_04_01 is left out: probe00 is done, run probe01 on its own with
#   python pipeline_run.py --session VF074_2026_04_01 --probe probe01
SESSIONS_BY_MOUSE = {
    "VF074": [
        "2026_04_02",
        "2026_03_24",
        "2026_03_25",
        "2026_03_26",
        "2026_03_31",
    ],
    "VF077": [
        "2026_04_21",
        "2026_04_28",
        "2026_04_29",
        "2026_04_30",
    ],
    "VF065": [
        "2025_12_17",
        "2025_12_18",
    ],
    "VF066": [
        "2025_11_26",
        "2025_12_04",
    ],
    "VF069": [
        "2025_12_03",
        "2025_12_04",
        "2025_12_06",
    ],
    "VF071": [
        "2025_12_18",
    ],
}
SESSION_LIST = [
    f"{mouse_id}_{session_date}"
    for mouse_id, session_dates in SESSIONS_BY_MOUSE.items()
    for session_date in session_dates
]

# Completed Kilosort outputs to reuse, identified per session and probe.
RESUME_AFTER_KILOSORT = set()
# Completed analyzers from the current pipeline version that can be reused.
RESUME_AFTER_ANALYZER = set()

KS_PARAMS = get_default_sorter_params("kilosort4")

# Kilosort keeps its high-pass and whitening. DREDge performs the only drift
# correction upstream, so Kilosort motion correction is disabled with nblocks=0.
KS_PARAMS.update(
    {
        "highpass_cutoff": 300,
        "do_CAR": False,
        "whitening_range": 32,
        "nblocks": 0,
        "Th_universal": 8,
        "Th_learned": 7,
        "batch_size": 60000,
        "n_jobs": 2,
        "chunk_duration": "1s",
    }
)

# Fast SpikeInterface DREDge AP preset (grid-convolution peak localization).
# Motion is estimated and interpolated on the 300-6000 Hz band-passed signal that
# Kilosort and the sorting analyzer then read.
DREDGE_PRESET = "dredge_fast"
DREDGE_OVERWRITE = True
DREDGE_N_JOBS = 6  # each worker peaks at ~1.3 GB of RAM
DREDGE_CHUNK_DURATION = "1s"
DREDGE_INTERPOLATION_KWARGS = {
    "border_mode": "force_extrapolate",
    "spatial_interpolation_method": "kriging",
    "sigma_um": 20.0,
    "p": 2,
}

# Bombcell unit-quality thresholds. A unit must pass every enabled MUA
# threshold to be labeled "good". Set a bound to None to disable that bound.
BOMBCELL_THRESHOLDS = bombcell_get_default_thresholds()
BOMBCELL_THRESHOLDS["mua"] = {
    "amplitude_median": {"greater": 30, "less": None, "abs": True},  # uV
    "snr": {"greater": 5, "less": None},
    "amplitude_cutoff": {"greater": None, "less": 0.2},
    "num_spikes": {"greater": 300, "less": None},
    # Minimum contamination supported at 90% confidence across 0.5-10 ms RP.
    "sliding_rp_violation": {"greater": None, "less": 0.1},
    "presence_ratio": {"greater": 0.5, "less": None},
}

# These are working copies on D:/coregistration_db. Delete each copied
# raw .bin after its compressed .cbin has been written successfully; the NAS
# originals remain untouched.
COMPRESS_KEEP_ORIGINAL = False
KS_REMOVE_EXISTING_FOLDER = True

# DREDge interpolation is materialized once and kept as the canonical corrected
# recording during processing. Remove it only after the complete probe succeeds.
REMOVE_PREPROCESSED_AFTER_SUCCESS = True
PREPROCESSED_CACHE_N_JOBS = 6
PREPROCESSED_CACHE_CHUNK_DURATION = "1s"

ANALYZER_N_JOBS = 1
ANALYZER_CHUNK_DURATION = "1s"

EXPORT_N_JOBS = 2
EXPORT_CHUNK_DURATION = "1s"

# Compress the exported spike times and cluster labels into a separate
# session/spikepack/probeXX.zarr store, then validate the complete round trip.
SPIKEPACK_ENABLED = True
SPIKEPACK_QUANTIZATION_US = 100
SPIKEPACK_ZARR_CHUNK_SIZE = 1_000_000
# Keep only Bombcell labels "good" and "non_soma_good" in the Zarr store.
SPIKEPACK_GOOD_ONLY = True
SPIKEPACK_OVERWRITE = True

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
