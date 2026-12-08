"""Compress raw SpikeGLX .bin recordings in place on the NAS.

For each session's rec/probeXX/*.ap.bin and *.lf.bin: compress to .cbin/.ch,
check the compressed file's hash and that it was made from this exact raw file
(SHA1 recorded in .ch == fileSHA1 in .meta), then delete the raw .bin.

    conda activate ephy_env
    python tests/compress_nas_recordings.py VF077_2026_04_21 VF077_2026_04_29 VF077_2026_04_30
"""

import argparse
import json
import sys
from pathlib import Path

import spikeglx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/ for config
from config import NAS_DATA_ROOT  # noqa: E402


def verify(cbin: Path) -> None:
    reader = spikeglx.Reader(cbin)
    try:
        with cbin.with_suffix(".ch").open("r", encoding="utf-8") as stream:
            compressed_sha1 = json.load(stream).get("sha1_uncompressed")
        acquisition_sha1 = getattr(reader.meta, "fileSHA1", None)
        if not compressed_sha1 or not acquisition_sha1:
            raise RuntimeError(f"missing SHA1 to compare for {cbin.name}")
        if compressed_sha1.upper() != acquisition_sha1.upper():
            raise RuntimeError(f"compressed source hash does not match metadata for {cbin.name}")
        if not reader.verify_hash():
            raise RuntimeError(f"compressed hash verification failed for {cbin.name}")
    finally:
        reader.close()


def compress_session(name: str) -> None:
    mouse, date = name.split("_", 1)
    session = NAS_DATA_ROOT / mouse / date
    rec = next((p for p in (session / "rec", session / "Rec") if p.is_dir()), None)
    if rec is None:
        raise FileNotFoundError(f"No rec folder in {session}")
    raws = sorted(rec.rglob("*.ap.bin")) + sorted(rec.rglob("*.lf.bin"))
    if not raws:
        print(f"[{name}] nothing to compress")
        return
    for raw in raws:
        cbin, ch = raw.with_suffix(".cbin"), raw.with_suffix(".ch")
        if cbin.exists() != ch.exists():
            raise RuntimeError(f"partial compression output next to {raw}; inspect it first")
        if not cbin.exists():
            print(f"[{name}] compressing {raw.relative_to(session)} ({raw.stat().st_size / 2**30:.1f} GiB)", flush=True)
            reader = spikeglx.Reader(raw)
            try:
                reader.compress_file(keep_original=True)
            finally:
                reader.close()
        print(f"[{name}] verifying {cbin.name}", flush=True)
        verify(cbin)
        raw.unlink()
        print(f"[{name}] deleted raw {raw.name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", nargs="+", help="MOUSE_YYYY_MM_DD")
    failures = {}
    for name in parser.parse_args().sessions:
        try:
            compress_session(name)
        except Exception as exc:
            failures[name] = str(exc)
            print(f"ERROR {name}: {exc}", flush=True)
    print("failed:" if failures else "all sessions compressed and verified", failures or "")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
