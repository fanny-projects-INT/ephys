# viewephys

`viewephys` is an external IBL application for visually inspecting raw
Neuropixels recordings. It is installed in a dedicated Conda environment so
that its Qt, IBL, and SpikeInterface dependencies do not modify `ephy_env`.

Official project: <https://github.com/int-brain-lab/viewephys>

## Activate the environment

Open an Anaconda Prompt or PowerShell terminal:

```powershell
conda activate viewephys
```

## Start the viewer

Open the application and select a recording from the File menu:

```powershell
viewephys
```

To request a specific raw binary file directly:

```powershell
conda activate viewephys

viewephys -f "F:\coregistration_db\VF087\2026_07_17\rec\probe01\myRun_g0_t0.imec1.ap.cbin"
```

Replace the example path with the actual recording path.

## Leave the environment

```powershell
conda deactivate
```

## Recreate the environment

The following commands follow the official installation instructions:

```powershell
conda create -n viewephys python=3.12
conda activate viewephys
python -m pip install viewephys
```

## Update viewephys

```powershell
conda activate viewephys
python -m pip install --upgrade viewephys
```

## Verify the installation

```powershell
python -c "import importlib.metadata as m; print(m.version('viewephys'))"
```

## Data-retention note

The ephys pipeline currently uses `COMPRESS_KEEP_ORIGINAL = False`, which
removes the original `.bin` files after compression. Perform raw-data visual
inspection before that deletion, or temporarily set
`COMPRESS_KEEP_ORIGINAL = True` in `../pipeline/config.py`.
