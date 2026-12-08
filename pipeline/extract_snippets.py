"""Collect ibleatools raw snippets from sessions with aligned histology.

Run --first on one recording before running the whole selected batch.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def alignment_choice(path: Path) -> str | None:
    """"manual" or "auto" when the alignment was chosen in the lab app, else None (offset rule)."""
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream).get("choice")
    except (OSError, ValueError, AttributeError):
        return None
    return value if value in ("manual", "auto") else None


def manual_shift_um(path: Path) -> int:
    """Shift of the manual alignment saved in the lab app (µm along the track, > 0 towards the surface), 0 if none."""
    try:
        with path.open(encoding="utf-8") as stream:
            return int(round(float(json.load(stream).get("manual_shift_um") or 0)))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def recordings(
    data_root: Path, sessions: list[str], max_offset_um: float,
    selected_probes: dict[str, set[str]] | None = None,
) -> list[tuple[str, Path, Path, Path]]:
    selected = []
    for session in sessions:
        try:
            mouse, date = session.split("_", 1)
        except ValueError as exc:
            raise ValueError(f"Expected Mouse_YYYY_MM_DD session name: {session}") from exc
        base = data_root / mouse / date
        probes = sorted((base / "rec").glob("probe*"))
        if not probes:
            raise FileNotFoundError(f"No probe folders in {base / 'rec'}")
        for probe in probes:
            if not probe.is_dir():
                continue
            if selected_probes is not None and probe.name not in selected_probes[session]:
                continue
            hist = base / "alf" / probe.name
            proposal = base / "auto_alignment" / probe.name
            metadata = proposal / "alignment_proposal.json"
            proposed_locations = proposal / "channel_locations.proposed.json"
            original_locations = hist / "channel_locations.json"
            picks = hist / "xyz_picks.json"
            # Choice made in the lab app (Recordings > Alignment); it overrides the offset rule.
            choice = alignment_choice(proposal / "alignment_choice.json")
            if choice == "manual":
                if not (original_locations.is_file() and picks.is_file()):
                    print(f"Skipping {session}/{probe.name}: manual alignment chosen but histology files missing")
                    continue
                shift = manual_shift_um(proposal / "alignment_choice.json")
                if shift:
                    # Written by the app when the shift was saved: the manual channels moved along the track.
                    shifted = proposal / "channel_locations.manual_shifted.json"
                    if not shifted.is_file():
                        print(f"Skipping {session}/{probe.name}: manual shift {shift:+d} um saved but {shifted.name} is missing")
                        continue
                    locations = shifted
                    print(f"{session}/{probe.name}: using the manual alignment shifted by {shift:+d} um (chosen in the app)")
                else:
                    locations = original_locations
                    print(f"{session}/{probe.name}: using the manual alignment (chosen in the app)")
            else:
                if not (metadata.is_file() and proposed_locations.is_file() and picks.is_file()):
                    print(f"Skipping {session}/{probe.name}: auto-alignment proposal or histology track missing")
                    continue
                with metadata.open(encoding="utf-8") as stream:
                    result = json.load(stream)
                if result.get("status") != "completed":
                    print(f"Skipping {session}/{probe.name}: auto-alignment has not completed")
                    continue
                offset = result.get("descriptive_delta_offset_um")
                if not isinstance(offset, (int, float)) or not (-float("inf") < offset < float("inf")):
                    raise ValueError(f"Missing or invalid auto-alignment offset: {metadata}")
                if choice == "auto":
                    locations = proposed_locations
                    print(f"{session}/{probe.name}: offset {offset:.0f} um; using the auto-alignment (chosen in the app)")
                elif abs(offset) > max_offset_um:
                    if not original_locations.is_file():
                        raise FileNotFoundError(f"Original alignment needed for fallback: {original_locations}")
                    locations = original_locations
                    print(
                        f"{session}/{probe.name}: offset {offset:.0f} um exceeds "
                        f"{max_offset_um:.0f} um; using original channel locations"
                    )
                else:
                    locations = proposed_locations
                    print(f"{session}/{probe.name}: offset {offset:.0f} um; using auto-alignment proposal")
            ap_files = sorted(probe.glob("*.ap.cbin")) or sorted(probe.glob("*.ap.bin"))
            if len(ap_files) != 1:
                raise ValueError(
                    f"Expected one AP recording in {probe}; found {len(ap_files)}. "
                    "Select each run explicitly before extracting."
                )
            ap = ap_files[0]
            meta = ap.with_name(ap.name.rsplit(".", 1)[0] + ".meta")
            if not meta.is_file():
                raise FileNotFoundError(f"Missing SpikeGLX metadata: {meta}")
            lf = ap.with_name(ap.name.replace(".ap.", ".lf."))
            lf_meta = meta.with_name(meta.name.replace(".ap.", ".lf."))
            if not lf.is_file() or not lf_meta.is_file():
                print(
                    f"Note for {session}/{probe.name}: no matching LF file/meta; "
                    "ibleatools requires these for NP1/3A (NP2 derives LF from AP)"
                )
            with picks.open(encoding="utf-8") as stream:
                if len(json.load(stream)["xyz_picks"]) < 2:
                    raise ValueError(f"At least two xyz picks required: {picks}")
            with locations.open(encoding="utf-8") as stream:
                if not any(k.startswith("channel_") for k in json.load(stream)):
                    raise ValueError(f"No aligned channels in {locations}")
            selected.append((f"{session}_{probe.name}", ap, locations, picks))
    if not selected:
        raise ValueError("No recordings with completed auto-alignment proposals were found")
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--session", action="append", help="Select all probes in a session; repeatable")
    selection.add_argument("--recording", action="append", help="Select one probe as SESSION/probeXX; repeatable")
    parser.add_argument("--output", required=True, type=Path, help="Shared HDF5 collection")
    parser.add_argument("--log-dir", type=Path, help="Default: <output parent>/snippet_logs")
    parser.add_argument("--first", action="store_true", help="Extract only the first eligible recording")
    parser.add_argument("--max-offset-um", type=float, default=750.0,
                        help="Use original channel locations above this absolute auto-alignment offset (default: 750)")
    args = parser.parse_args(argv)
    if sys.version_info < (3, 12):
        parser.error("ibleatools requires Python 3.12 or newer")
    if not (0 <= args.max_offset_um < float("inf")):
        parser.error("--max-offset-um must be finite and nonnegative")

    try:
        import h5py

        selected_probes = None
        sessions = args.session
        if args.recording:
            selected_probes = {}
            for item in args.recording:
                try:
                    session, probe = item.split("/", 1)
                except ValueError as exc:
                    raise ValueError(f"Expected SESSION/probeXX: {item}") from exc
                if probe not in ("probe00", "probe01"):
                    raise ValueError(f"Expected probe00 or probe01: {item}")
                selected_probes.setdefault(session, set()).add(probe)
            sessions = list(selected_probes)
        items = recordings(args.data_root, sessions, args.max_offset_um, selected_probes)
        output = args.output.resolve()
        log_dir = (args.log_dir or output.parent / "snippet_logs").resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        existing = set()
        if output.exists():
            with h5py.File(output, "r") as collection:
                existing = set(collection["recordings"])
        pending = [item for item in items if item[0] not in existing]
        if args.first:
            pending = pending[:1]
        for name, ap, locations, picks in pending:
            # The ibleatools CLI has no --log-level option. Configure Python
            # logging before loading its console entry point.
            command = [
                sys.executable, "-c",
                "import logging; from importlib.metadata import entry_points; "
                "logging.basicConfig(level=logging.INFO); "
                "next(iter(entry_points(group='console_scripts', name='ibleatools-snippets'))).load()()",
                str(ap), "-o", str(output),
                "--name", name, "--channel-locations", str(locations),
                "--xyz-picks", str(picks),
            ]
            log_path = log_dir / f"{name}.log"
            print(f"Extracting {name} -> {output}; log: {log_path}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                log.write("Command: " + subprocess.list2cmdline(command) + "\n")
                log.flush()
                process = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                )
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                if process.wait():
                    raise RuntimeError(f"Extraction failed for {name}; see {log_path}")
        print(f"Finished: {len(pending)} extracted, {len(existing)} already in {output}")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
