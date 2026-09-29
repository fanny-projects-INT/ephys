"""Migrate legacy recordings, then run the Neuropixels processing pipeline."""

import runpy
import sys


if __name__ == "__main__":
    sys.argv.insert(1, "--convert-legacy")
    runpy.run_module("pipeline_runner", run_name="__main__")
