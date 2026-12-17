"""Write the IBL alignment GUI session YAML of existing sessions in coregistration_db.

One file per recording session, ``<mouse>/<YYYY_MM_DD>/<mouse>_<YYYY_MM_DD>.yaml``, with every
probe of the session (both probes of a dual insertion). The pipeline already writes it for new
sessions; this script is for sessions processed before, or to refresh them all. The YAML content
is defined in ``../pipeline/alignment_gui_yaml.py``.

Usage::

    python make_session_yamls.py            # all mice, keeps existing YAML files
    python make_session_yamls.py VF087      # one mouse
    python make_session_yamls.py --force    # rewrite existing generated YAML files
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from alignment_gui_yaml import SESSION_PATTERN, session_yaml_path, write_session_yaml  # noqa: E402

DATABASE_ROOT = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mice", nargs="*", help="Mouse folders to process (default: all)")
    parser.add_argument("--force", action="store_true", help="Rewrite existing generated YAML files")
    args = parser.parse_args()

    mice = [DATABASE_ROOT / m for m in args.mice] or sorted(p for p in DATABASE_ROOT.iterdir() if p.is_dir())
    written = kept = 0
    for mouse_dir in mice:
        for session_dir in sorted(p for p in mouse_dir.iterdir() if p.is_dir() and SESSION_PATTERN.match(p.name)):
            existed = session_yaml_path(session_dir).exists()
            path = write_session_yaml(session_dir, overwrite=args.force)
            if path is None:
                continue
            if existed and not args.force:
                kept += 1
            else:
                print(f"wrote {path}")
                written += 1
    print(f"\n{written} written, {kept} kept (already there)")


if __name__ == "__main__":
    main()
