# Auditing football substitution decisions

**2018 FIFA World Cup · v2-T.2**  
64 matches · 32 teams · 557 outfield players · 23,523 player evaluations

Which player should the coaching staff review at the next break in play? This repository accompanies the article on football substitution decisions. It lets you reconstruct the list a coach would have seen at a particular minute, inspect the evidence behind a player's position and see how the list changes when you adjust the fuzzy rules' influence.

[Download the dataset](data/world_cup_2018.csv.gz) · [Look up a column](data/README.md) · [Reproduce the analysis](docs/reproduction.md) · [Check the data sources](docs/origin.md)

## Weighted PageRank in v2-T.2

For each match, team and five-minute window, we count completed passes from the
passer to the inferred receiver. We use weighted PageRank with damping 0.85 on
all directed networks. Teleportation and redistribution from players without
outgoing edges are uniform. The graph includes inferred pass endpoints. Other
players receive zero network share. If there are no edges, all players recorded
in the window receive equal shares, as in a graph consisting entirely of sinks.

The eight existing linear weights remain in place, including degree shares,
betweenness and closeness. PageRank supplies the separate network term.

```text
T_i = 0.80 * linear_i + 0.20 * goals_i
S   = max(sum(T_j), 0) within the match, team and window
net_i = pagerank_i * S
raw_i = 0.75 * T_i + 0.25 * net_i
```

If S is 13 and a player's PageRank is 0.20, that player receives 2.60 before
weighting and 0.65 after weighting. A technical score of 3 gives 2.90 overall.
Sum all technical contributions before applying the zero floor. For example,
3 + 2 - 6 = -1, so every network allocation is zero and each player keeps
0.75 times their own technical contribution. When the team total is positive,
the network accounts for 25% of the combined team score before eligibility
filtering, including goalkeepers and players who leave during the window.

Each nonempty graph must have finite nonnegative probabilities, unit total mass
and a maximum absolute stationary residual at most 1e-12. Run
`python -m tests.regression` to compare synthetic networks with NetworkX.
See [the manuscript insert](docs/pagerank.tex) for the equations.

## Other corrections carried over from v2-T.1

The bundled CSV and its published checkpoints belong to v2-T. The corrected code
writes new results to `outputs/` on an explicit build. Its tournament totals have
yet to be measured. Use the original v2-T code to reproduce the archived CSV.

- A pass contributes to the linear score and the network only with tag 1801 and
  without 1802. Receivers are still inferred from the next eligible teammate.
  Distinct actions can share a timestamp. Duplicate provider IDs count once per match.
- Degree features are shares of completed edges. Path lengths use reciprocal counts.
- Firing strengths at or below 1e-9 become zero before aggregation and explanation.
  For booked defenders, the larger of the booked and unbooked modifiers applies
  before score clipping. The trace preserves the actual rule activations.
- Run `python -m tests.regression` for synthetic checks.

## Start with the published results

[Download the repository](https://github.com/Pedro-Passos77/AI-Assisted-Substitution-Decisions-A-Fuzzy-Logic-Approach-to-Real-Time-Game-Management/archive/refs/heads/main.zip) and extract it, or clone it with Git. Run the following command from the repository root with Python 3.11. It checks the dataset's SHA-256 digest, counts, row keys, and a published example using only the Python standard library.

```sh
python main.py check
```

The [compressed CSV](data/world_cup_2018.csv.gz) contains all **203 fields** in one table. Each row represents one eligible outfield player at the end of a five-minute window. A player who enters at minute 63 receives their first score at minute 65. That observation counts once in the running mean, and the fuzzy system receives two minutes of playing time.

## Inspect Brazil's options at minute 70

Paulinho's contribution in the latest window ranked lowest among the seven midfielders on the pitch. His running mean across 14 windows was still 0.5306. Only the neutral rule, R14, fired. His priority was **46.94 out of 100**, fourth among Brazil's eligible players. He left in minute 73.

![Paulinho's window ranks and running mean above his substitution priority. The vertical line marks his exit at minute 73.](docs/paulinho.png)

Run this example from the repository root with pandas installed. The first row of the printed table is the highest-priority candidate for Brazil. The example uses the last completed evaluation before Paulinho's exit.

```python
import pandas as pd

scores = pd.read_csv("data/world_cup_2018.csv.gz", low_memory=False)
brazil = scores.query("matchId == 2058011 and team == 'Brazil' and t == 70")
fields = ["name", "role", "q", "P", "D", "rules", "score", "rank"]
print(brazil.sort_values("rank")[fields].round(4).to_string(index=False))
```

### Read the score

| Field | Question it answers |
| --- | --- |
| `q` | How did the player's contribution in this window compare with players in the same role on both teams? |
| `P` | What is the mean of those relative contributions since the player entered? |
| `D` | How much did that mean change in the latest window? |
| `rules` | Which rules responded to the player's current state? |
| `score` | How urgently does this policy suggest reviewing the player? |
| `rank` | Where does the player stand among eligible teammates at this checkpoint? |

The baseline is `100 × (1 − P)`. The fuzzy system adds `0.25 × modifier` and clips the result to the range 0–100. Higher scores indicate higher priority. A score strictly above 90 triggers an alert. The list can have a leader even when nobody crosses that threshold.

A score of 80 does not mean an 80% chance of a substitution. The log records when a coach made a change. It cannot tell us when the coach first noticed a problem or what would have happened after a different choice.

## Open the offline viewer

Create and activate a Python 3.11 environment, then run:

```sh
python -m pip install -r requirements.txt
python main.py inspect
python main.py dashboard
```

Open `outputs/Replay.html` in a browser. Choose a match, team and minute. Select a player to inspect the contribution history and the strength of each active rule. Set the context weight to zero to compare the same decision with the inverse running mean. The viewer reads the published table locally.

## Find the implementation

| Directory | What to inspect |
| --- | --- |
| [data/](data/) | The player-window table, its dictionary, input checksums and the [consolidation script](data/consolidate.py) |
| [metric_calculator/](metric_calculator/) | [Match clock and eligible lineups](metric_calculator/replay.py), event contributions and [pass networks](metric_calculator/pass_graph.py) |
| [fuzzy_system/](fuzzy_system/) | [Membership functions](fuzzy_system/membership.csv), [17 executable rules](fuzzy_system/rules.py) and [inference](fuzzy_system/inference.py) |
| [analysis/](analysis/) | [Baselines, rule ablations, weight sensitivity and observed departures](analysis/measure.py) |
| [visualization/](visualization/) | [Player trajectories](visualization/figures.py) and the [offline viewer](visualization/viewer.py) |
| [tests/](tests/) | [Dataset checks](tests/dataset.py) and [reconstruction using only earlier events](tests/prefix.py) |

## Reuse the data

For retrospective analysis, the table includes recorded substitutions, final results and match summaries. For an analysis of information available at a decision time, follow the [time and outcome guidance](data/README.md#which-columns-can-i-use-at-decision-time) before selecting features. The [reproduction guide](docs/reproduction.md) distinguishes verification, consolidation of saved tables and a full replay from raw events.

[Code license](LICENSE) · [Data provenance and version hashes](docs/origin.md)
