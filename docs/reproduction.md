# Reproduction guide

## Verify the archived results

Start at the repository root with Python 3.11. The published table and its digest are part of this checkout. The default command opens the table read-only. It checks the SHA-256 digest, distinct keys, clock alignment, published counts and the Brazil–Belgium example.

```sh
python main.py check
```

| Observation | Expected count |
| --- | ---: |
| Tournament fixtures | 64 |
| Match checkpoints | 1,182 |
| Team rankings | 2,364 |
| Outfield player appearances across matches | 1,640 |
| Player windows | 23,523 |
| Priorities strictly above 90 | 330 |
| Separate alert episodes | 231 |
| Departures with an eligible earlier checkpoint | 380 |
| First sustained declines | 284 |

The published CSV is the only table needed for the [worked example](../README.md). Select one record per match before adding repeated match totals. The [data dictionary](../data/README.md) marks fields that depend on later events.

## Set up the analytical environment

We archived the results using Python 3.11.9. Create an environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS. Install the pinned dependencies and load the pass-graph functions and the 17 fuzzy rules.

```sh
python -m pip install -r requirements.txt
python main.py inspect
```

## Explore a recorded match

Run `python main.py dashboard` and open `outputs/Replay.html`. Start with Brazil at minute 70. Paulinho has team rank 4 and priority 46.94. Select the checkpoint at minute 55 to see Gabriel Jesus leading the team at 63.94 before his recorded exit at 58.

The HTML embeds the tournament data and filters each trajectory at the chosen time. Its optional interaction check runs with `node tests/check_view.js`. The [prefix test](../tests/prefix.py) asks a different question. It truncates event histories before graph construction and checks that future observations did not influence an earlier priority.

## Consolidate saved tables

If you have the intermediate exports, use `python main.py pack --cache TABLES --raw CSV_DIR --output NEW.csv`. Replace TABLES with the directory of processed match files and CSV_DIR with the folder containing the match sheets and player registry. Pick a fresh destination. The [consolidation script](../data/consolidate.py) lists the required joins and checks that the original fields survive export.

The paired comparison from v2 supplies the optional `reference_v2` field. The archived release has 203 columns. Without the earlier comparison, a fresh export has 202 columns and retains every v2-T score.

## Replay the tournament from raw inputs

This is the only operation that processes all matches. Use a separate clean checkout for a new run. A build stops when it finds existing outputs so you can preserve prior calculations.

1. Place the three CSVs listed below in `data/raw/`. The [input hashes](../data/raw.sha256) identify the specific exports used for the article. See [provenance](origin.md) for their source.
    - `events_World_Cup.csv`
    - `matches_World_Cup.csv`
    - `players.csv`
2. To include the paired comparison, place `prioridades.csv.gz` in `data/input/`. Its [input hash](../data/input.sha256) identifies the saved reference. The program loads the reference only for comparison after computing the tournament priorities.
3. Run `python main.py build`. The [entry point](../main.py) fixes the Python hash seed, limits numerical library threads, and lists the processing steps in execution order.
4. Inspect `outputs/world_cup_2018.csv`, the tables in `outputs/supplement/`, the figures and the viewer. The original events and rosters stay outside version control.

For a numeric comparison across machines, align records by the four-part key and use full-precision values. The temporal test uses an absolute tolerance of 1e-7. The published SHA-256 applies to the exact gzip bytes, which also include compression metadata.

## Reconstruct the clock

A player entering at minute 63 receives a score at 65 with two minutes of exposure and one full observation in the running mean. For a substitution at minute `m`, use the last strictly earlier checkpoint: `5 × floor((m − 1) / 5)`. A departure at 73 uses 70. A departure at exactly 70 uses 65. The match sheets record changes to the nearest reported minute.

The five-minute blocks follow period order. An action at 45+2 first becomes available at 50. It precedes the second-half actions in that block. A regulation match stops at 90. Extra time can extend the nominal clock to 120. Penalty shoot-outs stay outside the analysis.
