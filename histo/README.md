# Histology: tracks and alignment

Everything for the histology side of the ephys data in one place:

| What | Where | Environment |
|---|---|---|
| Probe tracing (BrainGlobe / brainreg / napari) | `brainglobe_environment.yml` | `brainglobe_env` |
| Brainreg tracks → IBL `xyz_picks.json` | `convert_xyz.py` | `ibl_alignment_gui` (or the old `ibl_env`) |
| Alignment GUI (new IBL app) | `ibl-alignment-gui/` | `ibl_alignment_gui` |

Copied on 2026-12-16 from `Documents\Histo_repo` (BrainGlobe launch, `convert_xyz.py`, env file);
the old pyqt5 GUI there (`iblapps`) is no longer supported by IBL.

## 1. Trace the probes in BrainGlobe

```powershell
conda activate brainglobe_env
napari
```

To recreate the environment on a new machine:

```powershell
conda env create -f brainglobe_environment.yml
```

## 2. Convert the Brainreg tracks to IBL `xyz_picks.json`

All probe tracks of a mouse:

```powershell
conda activate ibl_alignment_gui
python convert_xyz.py VF087
```

One session only:

```powershell
python convert_xyz.py VF087 2026_03_25
```

Tracks are read from
`\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db\<mouse>\brainreg\segmentation\atlas_space\tracks`.
Each `[<mouse>_]YYYY_MM_DD_probeNN.npy` track is written to
`\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db\<mouse>\YYYY_MM_DD\alf\probeNN\xyz_picks.json`
(existing files are overwritten). Only the `.npy` holds coordinates; the `.csv` next to it is a region table.

## 3. Align in the IBL alignment GUI

New app: <https://github.com/int-brain-lab/ibl-alignment-gui> ·
documentation: <https://int-brain-lab.github.io/ibl-alignment-gui/>

Offline mode (local files, no Alyx account):

```powershell
conda activate ibl_alignment_gui
alignment-gui
```

Open a session from its **session YAML**, one per recording session, in its folder:
`coregistration_db\<mouse>\<YYYY_MM_DD>\<mouse>_<YYYY_MM_DD>.yaml` (`...` → **Open session YAML…**,
or `alignment-gui -y <file>`). A dual insertion opens with both probes. The YAML gives the GUI the features in
`auto_alignment\probeNN\channel_features.pqt`; opening the `alf\probeNN` folder alone leaves
`Feature Plots` and `Prediction Plots` greyed out. Spike sorting and `xyz_picks.json` are read
from `alf\probeNN`, and the alignment is written there (`channel_locations.json`,
`prev_alignments.json`), like the old GUI.

The pipeline writes this file itself (`pipeline/alignment_gui_yaml.py`): after publishing a
session to the NAS, and again after the auto-alignment has computed the features. For sessions
processed before, write the missing files (existing ones are kept; `--force` rewrites them):

```powershell
python make_session_yamls.py
```

Installed with the `ephysatlas` extra (ibleatools, torch, xgboost), so the **Prediction Plots** menu
(XGBoost and transformer region decoders) and **Auto-alignment** are available. The models need
per-channel features computed with ibleatools (a features parquet next to the data); they are
downloaded from Hugging Face on first use and cached in `~/.cache/ephysatlas/models`.
Predictions are a second opinion, not ground truth.

### Reinstall / update the GUI

```powershell
conda create -y -n ibl_alignment_gui python=3.12
conda activate ibl_alignment_gui
cd ibl-alignment-gui
git pull
python -m pip install -e ".[ephysatlas]"
```

## Old GUI (for reference)

```powershell
conda activate ibl_env
python -m atlaselectrophysiology.ephys_atlas_gui -o True
```
