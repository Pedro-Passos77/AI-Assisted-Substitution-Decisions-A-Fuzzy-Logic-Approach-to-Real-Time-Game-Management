"""Render a local audit from the published player windows."""
import runpy
import sys
from common import ROOT

if __name__ == "__main__":
    sys.argv = ["viewer", str(ROOT / "data" / "world_cup_2018.csv.gz")]
    runpy.run_module("visualization.viewer", run_name="__main__")
