"""Convert Brainreg probe tracks to IBL ``xyz_picks.json`` files.

Convert all available sessions for a mouse::
    conda activate ibl_env
    python convert_xyz.py VF074

Optionally provide a session date to convert only that session::
    python convert_xyz.py VF087 2026_03_25
The database architecture and probe names are detected automatically.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from iblatlas.atlas import AllenAtlas


DATABASE_ROOT = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db")
ATLAS_RES_UM = 25
CCF_ORDER = "apdvml"

TRACK_NAME_PATTERN = re.compile(
    r"^(?:(?P<subject>.+)_)?(?P<date>\d{4}_\d{2}_\d{2})_"
    r"(?P<probe>probe\d+)\.npy$",
    re.IGNORECASE,
)


def infer_output_path(track_npy: Path) -> Path:
    """Infer the corresponding session ALF directory from a track filename."""
    match = TRACK_NAME_PATTERN.match(track_npy.name)
    if match is None:
        raise ValueError(
            "Track filename must look like "
            "'[<subject>_]YYYY_MM_DD_probeNN.npy'; got "
            f"'{track_npy.name}'"
        )

    brainreg_dir = next(
        (parent for parent in track_npy.parents if parent.name.lower() == "brainreg"),
        None,
    )
    if brainreg_dir is None:
        raise ValueError(f"Could not find a Brainreg parent directory for: {track_npy}")

    subject_dir = brainreg_dir.parent
    subject = match.group("subject")
    if subject is not None and subject_dir.name.lower() != subject.lower():
        raise ValueError(
            f"Filename subject '{subject}' does not match folder '{subject_dir.name}'"
        )

    session_date = match.group("date")
    probe = match.group("probe").lower()
    return subject_dir / session_date / "alf" / probe / "xyz_picks.json"


def convert_track(track_npy: Path, output_json: Path | None = None) -> Path:
    track_npy = track_npy.expanduser().resolve()
    if not track_npy.is_file():
        raise FileNotFoundError(f"Track not found: {track_npy}")

    output_json = output_json or infer_output_path(track_npy)
    # Brainreg's .csv next to the .npy is a region table, not coordinates:
    # only the .npy holds the CCF points.
    xyz_ccf = np.load(track_npy)

    if xyz_ccf.ndim != 2 or xyz_ccf.shape[1] != 3:
        raise ValueError(f"Invalid track shape {xyz_ccf.shape}; expected (N, 3)")
    if not np.isfinite(xyz_ccf).all():
        raise ValueError("Track contains NaN or infinite values")

    atlas = AllenAtlas(ATLAS_RES_UM)
    xyz_um = atlas.ccf2xyz(xyz_ccf, ccf_order=CCF_ORDER) * 1e6
    span_um = np.ptp(xyz_um, axis=0)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as stream:
        json.dump({"xyz_picks": xyz_um.tolist()}, stream, indent=2)

    print(f"Track:  {track_npy}")
    print(f"Points: {len(xyz_um)}")
    print(f"Span [ML AP DV] in um: {span_um}")
    print(f"Output: {output_json}")
    return output_json


def find_session_tracks(mouse: str, session: str | None = None) -> list[Path]:
    """Return probe tracks for a mouse, optionally restricted to one session."""
    tracks_dir = (
        DATABASE_ROOT
        / mouse
        / "brainreg"
        / "segmentation"
        / "atlas_space"
        / "tracks"
    )
    if not tracks_dir.is_dir():
        raise FileNotFoundError(f"brainreg tracks directory not found: {tracks_dir}")

    tracks = []
    for path in tracks_dir.iterdir():
        match = TRACK_NAME_PATTERN.fullmatch(path.name)
        if (
            path.is_file()
            and match is not None
            and (match.group("subject") is None or match.group("subject").lower() == mouse.lower())
            and (session is None or match.group("date") == session)
        ):
            tracks.append(path)
    tracks.sort()
    if not tracks:
        raise FileNotFoundError(
            f"No track found for mouse {mouse}, "
            f"session {session or 'all'}, in {tracks_dir}"
        )
    return tracks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Brainreg tracks for all or one session of a mouse to IBL xyz_picks.json"
    )
    parser.add_argument(
        "mouse",
        help="Mouse identifier, for example VF087",
    )
    parser.add_argument(
        "session",
        nargs="?",
        help="Optional session date in YYYY_MM_DD format; omitted = all sessions",
    )
    args = parser.parse_args()

    if args.session is not None and not re.fullmatch(r"\d{4}_\d{2}_\d{2}", args.session):
        parser.error("session must use the YYYY_MM_DD format")

    tracks = find_session_tracks(args.mouse, args.session)
    print(f"Found {len(tracks)} probe track(s) for {args.mouse} / {args.session or 'all sessions'}\n")
    for track in tracks:
        convert_track(track)
        print()


if __name__ == "__main__":
    main()
