"""Shared paths, roster readers and frozen input conventions."""
from pathlib import Path
import sys, os, ast, inspect, re
import numpy as np
import pandas as pd
from contextlib import redirect_stdout,redirect_stderr

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "outputs"
data = ROOT / "data" / "raw"
archive = ROOT / "data" / "input"
reports = HERE / "supplement"

def function(mod,keyword):
    opts=[v for k,v in vars(mod).items() if callable(v) and keyword in k.lower() and getattr(v,'__module__','')==mod.__name__]
    if len(opts)!=1:raise ValueError((keyword,[v.__name__ for v in opts]))
    return opts[0]
def col(df,pattern):
    return next(c for c in df if re.search(pattern,c,re.I))
keys=['matchId','teamId','playerId','intervalo']
group=['matchId','teamId','intervalo']
def read_events():
    raw=pd.read_csv(next(data.glob('events*.csv')),low_memory=False)
    return raw.loc[raw.matchPeriod.ne('P')].copy()
def roster_data():
    matches=pd.read_csv(next(data.glob('matches*.csv')))
    players=pd.read_csv(data/'players.csv')
    return matches,players
def id_col(table):
    return col(table,'^w.y?Id$')
def v2():
    return pd.read_csv(next(archive.glob('*.csv.gz'))).sort_values(keys)


def source_key():
    """Scope intermediate results to the implementation and its pinned dependencies."""
    from hashlib import sha256
    digest = sha256()
    for path in sorted([ROOT/'common.py', ROOT/'requirements.txt', ROOT/'VERSION',
                        *ROOT.glob('*/[!_]*.py')]):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:20]
