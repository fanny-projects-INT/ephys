"""Repair SpikeGLX metadata left incomplete after an unclean acquisition stop.

The script derives ``fileSizeBytes`` and ``fileTimeSecs`` from each raw ``.bin``
file. It performs a dry run by default and only writes with ``--apply``.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


BACKUP_SUFFIX = ".before_repair.bak"


def read_meta(path: Path) -> tuple[list[str], dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    values = {}
    for line in lines:
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return lines, values


def set_meta_value(lines: list[str], key: str, value: str) -> None:
    prefix = f"{key}="
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            lines[index] = prefix + value
            return

    # Keep the file-level fields together near the beginning of the metadata.
    insertion_index = next(
        (index + 1 for index, line in enumerate(lines) if line.startswith("fileCreateTime=")),
        0,
    )
    lines.insert(insertion_index, prefix + value)


def repair_pair(bin_path: Path, apply: bool) -> bool:
    meta_path = bin_path.with_suffix(".meta")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata file for {bin_path}")

    lines, values = read_meta(meta_path)
    try:
        sample_rate = float(values["imSampRate"])
        channel_count = int(values["nSavedChans"])
    except KeyError as exc:
        raise ValueError(f"{meta_path}: missing required field {exc.args[0]}") from exc

    # SpikeGLX imec binary samples are signed 16-bit integers.
    frame_size = channel_count * 2
    file_size = bin_path.stat().st_size
    remainder = file_size % frame_size
    if remainder:
        raise ValueError(
            f"{bin_path}: {remainder} trailing bytes do not form a complete "
            f"{frame_size}-byte sample frame"
        )

    sample_count = file_size // frame_size
    duration = sample_count / sample_rate
    expected = {
        "fileSizeBytes": str(file_size),
        "fileTimeSecs": f"{duration:.10f}".rstrip("0").rstrip("."),
    }
    changes = {key: value for key, value in expected.items() if values.get(key) != value}

    status = "CHANGE" if changes else "OK"
    print(
        f"[{status}] {bin_path.name}: samples={sample_count}, "
        f"duration={duration:.4f}s"
    )
    for key, value in changes.items():
        print(f"         {key}: {values.get(key, '<missing>')} -> {value}")

    if not changes or not apply:
        return bool(changes)

    backup_path = meta_path.with_name(meta_path.name + BACKUP_SUFFIX)
    if backup_path.exists():
        raise FileExistsError(
            f"Backup already exists: {backup_path}. Refusing to overwrite it."
        )
    shutil.copy2(meta_path, backup_path)

    for key, value in expected.items():
        set_meta_value(lines, key, value)

    temporary_path = meta_path.with_name(meta_path.name + ".repair_tmp")
    temporary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary_path.replace(meta_path)
    print(f"         repaired; backup={backup_path.name}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair file size and duration in incomplete SpikeGLX .meta files."
    )
    parser.add_argument("recording_folder", type=Path, help="Folder containing probe subfolders")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write repaired metadata; without this option, only report proposed changes.",
    )
    args = parser.parse_args()

    recording_folder = args.recording_folder.resolve()
    bin_files = sorted(recording_folder.rglob("*.bin"))
    if not bin_files:
        raise FileNotFoundError(f"No .bin files found below {recording_folder}")

    print(f"Mode: {'APPLY' if args.apply else 'DRY RUN'}")
    print(f"Folder: {recording_folder}")
    changed = sum(repair_pair(path, apply=args.apply) for path in bin_files)
    print(f"Checked {len(bin_files)} file(s); {changed} need or received changes.")
    if not args.apply and changed:
        print("Run again with --apply to write the corrections.")


if __name__ == "__main__":
    main()
