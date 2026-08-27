from pathlib import Path
from spikeinterface.sorters import get_default_sorter_params
from spikeinterface.curation import bombcell_get_default_thresholds

DATA_ROOT = Path("F:/Data_Mice_IBL")
DB_PATH = Path(r"F:\Data_Mice_IBL\full_db_all_rigs.feather")

KS_PARAMS = get_default_sorter_params("kilosort4")

# Kilosort 4 preprocessing and spike-sorting options.
# These values match the defaults from Kilosort 4.0.21, so changing this block
# is optional. Set nblocks=0 if drift was already corrected upstream; use 1 for
# rigid drift correction or (for example) 5 for non-rigid correction.
KS_PARAMS.update(
    {
        "highpass_cutoff": 300,
        "do_CAR": False,
        "whitening_range": 32,
        "nblocks": 3,
        "binning_depth": 5,
        "drift_smoothing": [0.5, 0.5, 0.5],
        "Th_universal": 9,
        "Th_learned": 8,
        "batch_size": 60000,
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
        "presence_ratio": {"greater": 0.7, "less": None},
        "drift_ptp": {"greater": None, "less": 100},  # um
    }
)

COMPRESS_KEEP_ORIGINAL = False
KS_REMOVE_EXISTING_FOLDER = True

ANALYZER_N_JOBS = 4
ANALYZER_CHUNK_DURATION = "1s"

EXPORT_N_JOBS = 4
EXPORT_CHUNK_DURATION = "1s"
