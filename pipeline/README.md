# Ephys Pipeline

Pipeline to process Neuropixels recordings using SpikeInterface DREDge,
Kilosort4, Bombcell, and ALF export.

## Overview

This pipeline runs the following steps for each session:

1. Compress raw .bin files to .cbin
2. Load AP recordings
3. Filter the AP band (300-6000 Hz), interpolate bad channels, apply the median reference
4. Estimate and apply non-rigid motion correction with DREDge AP
5. Materialize the corrected filtered recording
6. Run Kilosort4 high-pass, whitening, and spike sorting
7. Compute sorting analyzers
8. Run Bombcell quality control using Sliding RP contamination
9. Export results to ALF format (IBL compatible)
10. Compress and validate spike times/labels with spikepack + Zarr
11. Compute and save behavior / ephys alignment

---

## Installation

Use the project environment:

conda activate ephy_env

Install dependencies:

pip install -r requirements.txt

SpikeInterface in `ephy_env` uses Zarr 2. Spikepack needs Zarr 3, so its
compression runs in a small separate environment:

```powershell
python -m venv .venv-spikepack
.\.venv-spikepack\Scripts\python.exe -m pip install -r requirements-spikepack.txt
```

---

## Configuration

Create a config.py file from the template:

cp config_template.py config.py

Then edit it:

from pathlib import Path
NAS_DATA_ROOT = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db")
NAS_RESULTS_ROOT = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\ephys")
DATA_ROOT = Path(r"D:\coregistration_db")
DB_PATH = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather")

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
preprocessed: temporary filtered recording corrected with DREDge
sorting_analyzer: SpikeInterface analyzer outputs  
bombcell: Bombcell QC outputs  
alf: exported ALF files for IBL GUI  
spikepack: chunked Zarr spike times/labels plus round-trip validation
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

Copy recordings from the NAS, process them on D:, and publish completed results back to the NAS:

python pipeline_run.py --session VF074_2026_04_02

For a test folder such as `NAS_DATA_ROOT/TEST/2026_12_01/rec/probe00`,
run a single probe without behavior alignment (no matching database row needed):

```powershell
python pipeline_run.py --session TEST_2026_12_01 --probe probe00 --skip-alignment
```

An explicitly named session does not need to be listed in `SESSION_LIST`.
The probe still needs a complete AP recording (`.ap.cbin`, `.ap.ch`, `.ap.meta`,
or the corresponding raw `.ap.bin` and `.ap.meta`).

Set `NAS_DATA_ROOT`, `NAS_RESULTS_ROOT`, `DATA_ROOT`, and `DB_PATH` in `config.py`
first. The pipeline copies `rec/` (or `Rec/`) from `NAS_DATA_ROOT` to `DATA_ROOT`,
runs there, then copies completed outputs (`alf`, `spikepack`, `ks`,
`sorting_analyzer`, `bombcell`, `motion`, `shift`, and `shift.txt` when present)
to the matching session under `NAS_RESULTS_ROOT`. Recordings stay in
`NAS_DATA_ROOT`, and the histology files of `alf/probeXX`
(`channel_locations.json`, `xyz_picks.json`, `prev_alignments.json`) are still
read from there.
It does not copy local `rec/` or `preprocessed/` back. After a successful full
run and verified NAS publication, it removes the local `rec/` copy to free
space on D:. If processing or publication fails, the local copy is retained
for recovery. Other local results remain available on D:.
Each copied file is verified with SHA-256 before it is written to `NAS_RESULTS_ROOT`.
An interrupted copy leaves a `.copying` file and can be retried. The behavior
database is read from `DB_PATH`. Keep sufficient
free space on D: for both the recordings and the temporary corrected signal.

Recompute alignment only (without rerunning preprocessing or Kilosort):

python pipeline_run.py --alignment-only

Rebuild analyzers from existing Kilosort outputs:

python pipeline_run.py --analyzer-only

Validate and export analyzers produced by the current pipeline version:

python pipeline_run.py --export-only

Restrict any mode to one configured session and/or probe:

python pipeline_run.py --export-only --session VF087_2026_07_15 --probe probe00

Spikepack compression runs after ALF export. It preserves the original ALF
arrays, validates cluster IDs and timing accuracy, and writes `validation.json`
in `spikepack/probeXX.zarr`. Configure it with `SPIKEPACK_QUANTIZATION_US`,
`SPIKEPACK_GOOD_ONLY`, and `SPIKEPACK_OVERWRITE` in `config.py`.
`SPIKEPACK_ENABLED = True` in the current configuration, so the normal run
(including the `TEST_2026_12_01` command above) creates
`TEST/2026_12_01/spikepack/probe00.zarr` locally on D: and publishes it to
the same relative path on the NAS after the session succeeds.
The pipeline invokes `spikepack_worker.py` with `.venv-spikepack` automatically.
The worker builds and validates the Zarr store in local temporary storage,
then copies and verifies its files before publishing to the NAS.

To add Spikepack to all already exported probes on the NAS without rerunning
sorting or ALF export, first preview and then run the batch:

```powershell
.\.venv-spikepack\Scripts\python.exe .\spikepack_worker.py --batch-root "\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db" --good-only --replace-different --dry-run
.\.venv-spikepack\Scripts\python.exe .\spikepack_worker.py --batch-root "\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db" --good-only --replace-different
```

The batch skips matching validated stores and probes without ALF spikes.
`--replace-different` rebuilds validated stores whose filtering or
quantization differs; other validated stores are untouched. Without this
option, different stores are reported as `EXISTS-DIFFERENT` and preserved.
An invalid or incomplete store is reported as `FAIL` and is never overwritten
automatically.

---

## Pipeline steps

compress_recordings  
→ Compress .bin files to .cbin  

load_recordings  
→ Load AP recordings  

prepare_recordings_for_dredge  
→ Phase shift and bad-channel detection  
→ Band-pass 300-6000 Hz, bad-channel interpolation and global median reference  
→ This one filtered signal is used by DREDge, Kilosort and the sorting analyzer  

estimate_dredge_motion  
→ Detect peaks, localize them with grid convolution, then estimate non-rigid motion with `dredge_fast` / `dredge_ap`  

apply_dredge_motion  
→ Apply kriging motion interpolation to the filtered signal, before whitening  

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
→ Write chunked `spikepack/probeXX.zarr` outside ALF and validate the round trip

compute_and_save_alignment  
→ Compute alignment between behavior and ephys using LF sync channel  
→ Robust one-to-one matching, affine fit and residual QC  
→ Prints a compact QC summary and saves alignment_affine.json  

---

## Notes

### Share raw snippets for ibleatools

With Python 3.12+, create a separate environment for snippet extraction:

```powershell
python -m venv .venv-snippets
.\.venv-snippets\Scripts\python.exe -m pip install git+https://github.com/int-brain-lab/ibleatools h5py
```

Select only sessions whose probes have completed and visually reviewed histology
auto-alignment. The standalone script reads each probe's SpikeGLX AP file under
`rec/probeXX`, its `auto_alignment/probeXX/channel_locations.proposed.json`,
and its `alf/probeXX/xyz_picks.json`. When the auto-alignment's absolute
descriptive offset exceeds 750 um, it uses the original
`alf/probeXX/channel_locations.json` instead. Change this guard with
`--max-offset-um`. A choice made in the lab app (Recordings > Alignment),
saved as `auto_alignment/probeXX/alignment_choice.json` (`{"choice": "manual" | "auto", ...}`),
overrides this rule: `manual` always uses `alf/probeXX/channel_locations.json`
(no completed proposal needed) and `auto` always uses the proposal. It skips probes without a completed
`alignment_proposal.json`. Review `auto_alignment/probeXX/alignment_comparison.png`
before extraction; the proposal metadata marks these results `review_required`.
First extract one recording and review its INFO
log, then rerun without `--first` to append the remaining recordings:

When the manual alignment is shifted in the app (steps of 50 µm, `manual_shift_um` in `alignment_choice.json`, > 0 = towards the brain surface), the app also writes `auto_alignment/probeXX/channel_locations.manual_shifted.json`: every channel translated by the shift along the track fitted to `xyz_picks.json`, with its Allen region read again. `extract_snippets.py` uses that file when the manual alignment is chosen with a non-zero shift.

```powershell
.\.venv-snippets\Scripts\python.exe extract_snippets.py --data-root "D:\coregistration_db" --session VF087_2026_07_08 --output "D:\snippets\aligned.h5" --first
.\.venv-snippets\Scripts\python.exe extract_snippets.py --data-root "D:\coregistration_db" --session VF087_2026_07_08 --output "D:\snippets\aligned.h5"
```

Repeat `--session` for further aligned sessions. Logs are saved in
`<output parent>/snippet_logs/`. Completed recording names in the HDF5 file
are skipped on rerun. A probe with multiple AP runs needs an explicit choice
of run before using this script.

To select individual probes from different sessions, repeat `--recording`
instead of `--session`:

```powershell
.\.venv-snippets\Scripts\python.exe extract_snippets.py --data-root "D:\coregistration_db" --recording VF087_2026_07_08/probe00 --recording VF088_2026_07_12/probe01 --output "D:\snippets\aligned.h5"
```

Run feature extraction and histology auto-alignment for an explicit batch:

```powershell
.\.venv-snippets\Scripts\python.exe auto_alignment.py batch --data-root "D:\coregistration_db" --recording VF087_2026_07_08/probe00 --recording VF088_2026_07_12/probe01
```

This writes each proposal under `<session>/auto_alignment/probeXX/` on D:.
Each selected probe needs its AP/LF recording pair and
`alf/probeXX/{xyz_picks,channel_locations}.json`. Failures are reported per
recording, and the command exits with an error if any selection fails.

- Supports probe00 and probe01  
- Works with compressed (.cbin) files  
- DREDge is the only motion-correction implementation. Kilosort motion
  correction is disabled (`nblocks=0`).
- The AP band is filtered once (300-6000 Hz) before DREDge. Motion is estimated
  and interpolated on that filtered signal, which Kilosort and the sorting
  analyzer then both read. Kilosort's own 300 Hz high-pass on an already
  filtered signal changes almost nothing.
- Never give the sorting analyzer an unfiltered signal. From 17 Sep to 10 Dec
  2026 it got one, and its waveforms, peak channels, depths, amplitudes, quality
  metrics (hence Bombcell labels) and the exported RMS were dominated by the LFP
  and per-channel offsets. Sessions processed in that period need their
  analyzer, Bombcell, ALF and spikepack rebuilt.
- The corrected recording in `preprocessed/` is a working cache. It is kept
  during DREDge, Kilosort, analyzer computation and ALF export, then removed
  only after the full probe and alignment succeed. A later analyzer rebuild
  requiring traces will regenerate it.
- `channel_locations.json`, `xyz_picks.json`, and `prev_alignments.json` are
  copied from the matching NAS `alf/probeXX` into the new ALF after export.
- If the behavior database contains several rows for the same mouse and date,
  every candidate is aligned to the ephys sync events. The candidate with
  valid residuals and the highest match fraction is selected automatically;
  its database index and `Version` are recorded in `alignment_affine.json`.
- Uses `sliding_rp_violation` as the sole Bombcell refractory-period quality
  metric. It reports the minimum contamination supported at 90% confidence
  while testing refractory periods from 0.5 to 10 ms; units must be below 10%
  contamination.
- Every analyzer must contain this metric. An incompatible analyzer is rejected
  and must be rebuilt with `python pipeline_run.py --analyzer-only`.
- Alignment uses LF sync channel  
- Alignment assumes same mouse name in behavior DB and ephys folder  
- Outputs can be overwritten depending on parameters  
- Errors are handled per probe  
