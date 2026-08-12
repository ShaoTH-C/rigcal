"""Every claim the README makes, in one run.

    python bench/run_all.py            # about four minutes on a laptop
    python bench/run_all.py --quick    # fewer Monte-Carlo runs, same shape

Each script is also runnable on its own. Nothing here writes to the repository.
"""

from __future__ import annotations

import argparse
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ("degeneracy", "conditioning", "covariance", "holdout", "outliers", "planning")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="fewer Monte-Carlo runs")
    ap.add_argument("--only", nargs="*", choices=SCRIPTS, help="run a subset")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    chosen = args.only or SCRIPTS
    started = time.perf_counter()
    for name in chosen:
        argv = [str(HERE / f"{name}.py")]
        if args.quick and name == "covariance":
            argv += ["--runs", "100"]
        sys.argv = argv
        runpy.run_path(argv[0], run_name="__main__")
    print(f"\n{len(chosen)} scripts in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
