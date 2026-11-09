# Ephys Pipeline

Pipeline to process Neuropixels recordings using SpikeInterface DREDge,
Kilosort4, Bombcell, and ALF export.

## Overview

This pipeline runs the following steps for each session:

1. Compress raw .bin files to .cbin
2. Load AP recordings
3. Build the broadband sorting signal and a temporary high-pass DREDge view
4. Estimate and apply non-rigid motion correction with DREDge AP
5. Materialize the corrected broadband recording
6. Run Kilosort4 high-pass, whitening, and spike sorting
7. Compute sorting analyzers
8. Run Bombcell quality control using Sliding RP contamination
9. Export results to ALF format (IBL compatible)
10. Compress and validate spike times/labels with spikepack
11. Compute and save behavior / ephys alignment

---

## Installation

Use the project environment:

conda activate ephy_env_2

Install dependencies:

pip install -r requirements.txt

---

## Configuration

Create a config.py file from the template:

cp config_template.py config.py

Then edit it:

from pathlib import Path
DATA_ROOT = Path(r"F:\Data_Mice_IBL")
DB_PATH = Path(r"F:\Data_Mice_IBL\full_db_all_rigs.feather")
LEGACY_DATA_ROOT = Path(r"\\server\share\legacy_coregistration_db")
MIGRATE_LEGACY_RECORDINGS = True

SESSIONS_BY_MOUSE = {
    "VF087": ["2026_07_10", "2026_07_11"],
    "VF088": ["2026_07_12"],
}
SESSION_LIST = [
    f"{mouse_id}_{session_date}"
    for mouse_id, session_dates in SESSIONS_BY_MOUSE.items()
    for session_date in session_dates
]

Optional parameters:

KS_PARAMS = {...}
DREDGE_PRESET = "dredge_fast"
DREDGE_N_JOBS = 2
DREDGE_CHUNK_DURATION = "1s"
COMPRESS_KEEP_ORIGINAL = False
KS_REMOVE_EXISTING_FOLDER = True

ANALYZER_N_JOBS = 2
ANALYZER_CHUNK_DURATION = "1s"

EXPORT_N_JOBS = 2
EXPORT_CHUNK_DURATION = "1s"

---

## Data structure

Only the rec/ folder is required at the beginning. All other folders are created automatically.

For legacy sessions, `ephys_pipeline_convertion.py` first copies only `Rec/` from
`LEGACY_DATA_ROOT` to `DATA_ROOT`. Complete files are skipped on reruns, and
old `KS`, `Brainreg`, and ALF processing outputs are not migrated. The three
histology JSON files are copied separately into the newly exported ALF.
Raw `.bin` files already converted locally to a complete `.cbin`/`.ch` pair
are also treated as migrated and are not copied from the NAS again.
When both formats exist in the legacy source itself, only the compressed pair
is migrated.

```
DATA_ROOT/
└── Mouse_ID/
    └── YYYY_MM_DD/
        ├── rec/
        │   └── probe00/
        │       ├── *.ap.bin / *.ap.cbin
        │       ├── *.lf.bin / *.lf.cbin
        │       ├── *.ap.meta
        │       └── *.lf.meta
        │
        ├── ks/
        │   └── probe00/
        ├── motion/
        │   └── probe00/
        ├── preprocessed/
        │   └── probe00/
        ├── sorting_analyzer/
        │   └── probe00/
        ├── bombcell/
        │   └── probe00/
        ├── alf/
        │   └── probe00/
        └── shift/
            └── probe00/
                └── alignment_affine.json
```

---

## Folder description

rec: raw or compressed SpikeGLX recordings  
ks: Kilosort4 outputs  
motion: DREDge parameters, detected peaks, locations, and motion field  
preprocessed: temporary broadband recording corrected with DREDge
sorting_analyzer: SpikeInterface analyzer outputs  
bombcell: Bombcell QC outputs  
alf: exported ALF files for IBL GUI  
spikepack: compressed spike times/labels plus round-trip validation
alignment_affine.json: full affine transform (a, b), residual metrics and QC status

---

## Session naming

Sessions must follow:

Mouse_ID_YYYY_MM_DD

Example:
VF074_2026_03_24

The pipeline automatically extracts:
- mouse ID
- date

Behavior and ephys must use the same Mouse_ID.

---

## Usage

Select the mice and dates in `config.py`:

SESSIONS_BY_MOUSE = {
    "VF087": ["2026_07_10", "2026_07_11"],
    "VF088": ["2026_07_12"],
}

Process normal recordings already organized under `DATA_ROOT`:

python ephys_pipeline.py

Migrate and process old recordings from `LEGACY_DATA_ROOT`:

python ephys_pipeline_convertion.py

Recompute alignment only (without rerunning preprocessing or Kilosort):

python ephys_pipeline.py --alignment-only

Rebuild analyzers from existing Kilosort outputs:

python ephys_pipeline.py --analyzer-only

Validate and export analyzers produced by the current pipeline version:

python ephys_pipeline.py --export-only

Restrict any mode to one configured session and/or probe:

python ephys_pipeline.py --export-only --session VF087_2026_07_15 --probe probe00

The conversion pipeline accepts the same options, for example:

python ephys_pipeline_convertion.py --session VF074_2026_03_25 --probe probe00

Test spike-time compression separately on one already exported probe:

```powershell
python -m pip install git+https://github.com/int-brain-lab/spikepack.git
python spikepack_trial.py `
  "F:\coregistration_db\VF074\2026_04_02\alf\probe00" `
  --output "F:\coregistration_db\VF074\2026_04_02\spikepack\probe00"
```

This leaves all original `.npy` files untouched. The script reloads the shard,
verifies exact cluster IDs and the timing-error bound, and writes
`validation.json`. Use
`--quantization-us 50` for a conservative 25 us maximum error, or keep the IBL
default of 100 us for a maximum error of 50 us. Re-running the same output
requires the explicit `--overwrite` flag.

---

## Pipeline steps

compress_recordings  
→ Compress .bin files to .cbin  

load_recordings  
→ Load AP recordings  

prepare_recordings_for_dredge  
→ Phase shift and bad-channel detection  
→ Broadband sorting signal: bad-channel interpolation and global median reference  
→ DREDge view: temporary 300 Hz high-pass of that broadband signal  

estimate_dredge_motion  
→ Detect peaks, localize them with grid convolution, then estimate non-rigid motion with `dredge_fast` / `dredge_ap`  

apply_dredge_motion  
→ Apply kriging motion interpolation to the broadband sorting branch, before whitening  

materialize_preprocessed_recordings  
→ Save the corrected recording permanently in `preprocessed/probeXX`  

run_kilosort4  
→ Apply Kilosort high-pass and local whitening, then run spike sorting  
→ Kilosort drift correction is disabled with `nblocks=0`  

build_sorting_analyzers  
→ Compute waveforms, templates, amplitudes, and quality metrics, including Sliding RP

run_bombcell  
→ Classify units (good / mua / noise); good units must have Sliding RP contamination < 0.1

export_alf  
→ Export to ALF format (IBL compatible)  

compress_session_spikes
→ Write `spikepack/probeXX` outside ALF and validate the complete round trip

compute_and_save_alignment  
→ Compute alignment between behavior and ephys using LF sync channel  
→ Robust one-to-one matching, affine fit and residual QC  
→ Prints a compact QC summary and saves alignment_affine.json  

---

## Notes

- Supports probe00 and probe01  
- Works with compressed (.cbin) files  
- DREDge is the only motion-correction implementation. Kilosort motion
  correction is disabled (`nblocks=0`).
- Motion is estimated on a temporary high-pass view before whitening, but applied to a
  separate broadband branch. Kilosort therefore applies the 300 Hz high-pass
  only once; there is no duplicated SpikeInterface/Kilosort high-pass.
- The corrected recording in `preprocessed/` is a working cache. It is kept
  during DREDge, Kilosort, analyzer computation and ALF export, then removed
  only after the full probe and alignment succeed. A later analyzer rebuild
  requiring traces will regenerate it.
- When `LEGACY_DATA_ROOT` is configured, `channel_locations.json`,
  `xyz_picks.json`, and `prev_alignments.json` are copied directly from the
  matching legacy `alf/probeXX` into the new ALF after export. No additional
  histology folder is created.
- If the behavior database contains several rows for the same mouse and date,
  every candidate is aligned to the ephys sync events. The candidate with
  valid residuals and the highest match fraction is selected automatically;
  its database index and `Version` are recorded in `alignment_affine.json`.
- Uses `sliding_rp_violation` as the sole Bombcell refractory-period quality
  metric. It reports the minimum contamination supported at 90% confidence
  while testing refractory periods from 0.5 to 10 ms; units must be below 10%
  contamination.
- Every analyzer must contain this metric. An incompatible analyzer is rejected
  and must be rebuilt with `python ephys_pipeline.py --analyzer-only`.
- Alignment uses LF sync channel  
- Alignment assumes same mouse name in behavior DB and ephys folder  
- Outputs can be overwritten depending on parameters  
- Errors are handled per probe  
