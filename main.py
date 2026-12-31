"""v2-T command line. Verify the published data by default."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEPS = {
    "metrics": "metric_calculator.replay",
    "fuzzy": "fuzzy_system.inference",
    "prefix": "tests.prefix",
    "comparisons": "analysis.measure",
    "figures": "visualization.figures",
    "viewer": "visualization.viewer",
    "export": "data.consolidate",
}
OPTIONS = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="0",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def check_filelist(manifest, directory):
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = directory / name
        if not path.is_file():
            raise SystemExit(f"Missing {path}. See README.md.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch: {path}")


def run_module(module, *arguments):
    print(f"> {module}", flush=True)
    subprocess.run([sys.executable, "-B", "-m", module, *arguments],
                   cwd=ROOT, env=OPTIONS, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["check","pack","inspect","build","dashboard"],
                        default="check", help="check is read-only. build is the only full replay.")
    parser.add_argument("--cache", type=Path, help="Folder of saved match tables for pack")
    parser.add_argument("--raw", type=Path, default=ROOT/"data"/"raw",
                        help="Roster and fixture CSVs for pack")
    parser.add_argument("--output", type=Path, help="New output CSV for pack")
    args = parser.parse_args()
    if args.action == "check":
        check_filelist(ROOT/"data"/"dataset.sha256", ROOT/"data")
        run_module("tests.dataset")
    elif args.action == "inspect":
        run_module("tests.installation")
    elif args.action == "pack":
        cache = args.cache or ROOT/"outputs"/"supplement"
        destination = args.output or ROOT/"outputs"/"world_cup_2018.csv"
        run_module(STEPS["export"], "--cache", str(cache.resolve()), "--raw", str(args.raw.resolve()),
                   "--output", str(destination.resolve()))
    elif args.action == "dashboard":
        run_module("visualization.dashboard")
    else:
        check_filelist(ROOT/"data"/"raw.sha256", ROOT/"data"/"raw")
        out = ROOT/"outputs"
        if out.exists() and any(out.iterdir()):
            raise SystemExit("Saved outputs found. Use check or pack, or choose a clean copy for a new study.")
        (out/"supplement").mkdir(exist_ok=True, parents=True)
        for module in STEPS.values():
            run_module(module)
        run_module("tests.dataset", str(out/"world_cup_2018.csv"))


if __name__=="__main__":
    main()
