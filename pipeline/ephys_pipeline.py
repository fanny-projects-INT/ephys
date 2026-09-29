"""Process recordings already organized under DATA_ROOT."""

import runpy


if __name__ == "__main__":
    runpy.run_module("pipeline_runner", run_name="__main__")
