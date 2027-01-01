"""Validate the final CSV with the Python standard library and stored checkpoints."""
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
import sys


def validate(path, *, published=False):
    rows = set()
    clocks = set()
    leaders = defaultdict(set)
    games = set()
    players = set()
    teams = set()
    counts = Counter()
    found = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        table = csv.DictReader(f)
        headers = table.fieldnames
        if len(set(headers))!=len(headers) or len(headers) - int('pagerank' in headers) not in (202,203):
            raise ValueError("Expected 202 fields plus optional frozen v2 score and PageRank share.")
        for row in table:
            mid, tid, pid, t = (int(row[x]) for x in ["matchId","teamId","playerId","t"])
            key = mid, tid, pid, t
            if key in rows or None in row or None in row.values():
                raise ValueError(f"Duplicate or malformed row {key}")
            rows.add(key)
            games.add(mid)
            players.add(pid)
            teams.add(tid)
            clocks.add((mid,t))
            if "pagerank" in row:
                if not 0 <= float(row["pagerank"]) <= 1 or not 0 <= float(row["net"]) < float("inf"):
                    raise ValueError(f"Invalid PageRank allocation at {key}")
                technical = .8 * float(row["linear"]) + .2 * float(row["g"])
                if abs(float(row["raw"]) - (.75 * technical + .25 * float(row["net"]))) > 1e-9:
                    raise ValueError(f"Inconsistent contribution at {key}")
            score = float(row["score"])
            if not 0 <= score <= 100 or t != (int(row["intervalo"])+1)*5:
                raise ValueError(f"Score or clock outside contract: {key}")
            if row["top"]=="True":
                leaders[mid,tid,t].add(pid)
            counts["targets"] += row["target"]=="True"
            counts["alerts"] += score>90
            counts["partial"] += int(row["minutes"])<5
            counts["declines"] += bool(row["decline_score_delta"])
            counts["episodes"] += row["episode"]=="True"
            if mid==2058011 and t==70 and row["name"]=="Paulinho":
                found["Paulinho"]=round(score,2),float(row["rank"])
    actual=(len(rows),len(games),len(teams),len(players),len(clocks),len(leaders))
    expected=(23523,64,32,557,1182,2364)
    if actual!=expected:
        raise ValueError((actual,expected))
    if counts["targets"] != 380 or counts["partial"] != 281 or counts["episodes"] > counts["alerts"]:
        raise ValueError(counts)
    if published and counts!=Counter(targets=380,alerts=330,partial=281,declines=284,episodes=231):
        raise ValueError(counts)
    if published and found.get("Paulinho")!=(46.94,4.0):
        raise ValueError(found)
    print(f"OK: {len(rows):,} rows | {len(headers)} fields | {len(games)} games | {len(teams)} teams | {len(players)} players")
    print("OK: no duplicates.", dict(counts), found)


if __name__=="__main__":
    default = Path(__file__).resolve().parents[1]/"data"/"world_cup_2018.csv.gz"
    path = Path(sys.argv[1]) if len(sys.argv)>1 else default
    validate(path, published=path.resolve() == default)
