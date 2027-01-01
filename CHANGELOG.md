# v2-T.2

- Apply weighted PageRank with damping 0.85 to every directed pass graph. Check
  mass, nonnegativity, finiteness and the fixed-point residual before scoring.
- Preserve the eight linear weights. Sum all signed technical scores in each team
  window, then clip the total at zero before scaling PageRank. A team total of
  -1 gives every player zero network points.
- Retain the share in `pagerank` and the scaled allocation in `net`.
- Add regression checks against NetworkX and verify the 13-point example.
- The archived v2-T CSV predates this change. No tournament replay has been run.

## v2-T.1 correction log (historical)

The bundled tournament CSV belongs to the frozen v2-T release. The combined impact of the following changes on the 64 matches has yet to be measured.

## Scoring

- For a booked defender, evaluate the same state twice, with and without the card. Use the larger centroid modifier before clipping the score. The explanation retains the actual rule activations and reports when the lower bound applies.
- Set firing strengths at or below 1e-9 to zero before aggregation. Single-player explanations and batch calculations share the same inference engine. With no active rule, the modifier is zero.

## Events and network metrics

- Credit a pass only if tag 1801 is present and 1802 is absent. Keep other passes in chronological order without pass credit or outgoing edges. Receivers are inferred from eligible teammates.
- Deduplicate by provider event ID within each match. Preserve distinct actions at identical timestamps.
- Use weighted eigenvector centrality for strongly connected graphs. For other graphs, replace the silent zero fallback with weighted PageRank, damping 0.85, uniform teleportation and uniform redistribution at sinks. Both vectors have unit L2 norm. The fallback changes the network metric.
- Use reciprocal edge counts for path distances. Divide weighted degrees by the number of inferred completed passes in the team window.

## Reproducibility

- Key feature, ablation and prefix caches by implementation and inputs. Remove the legacy environment switch for period, goal and fallback handling.
- Reserve published score checkpoints for the archived CSV. Validate score and alert consistency in new builds.
- Decode escaped Unicode names in plots and document the dataset version in the README.

## Regression checks

Run `python -m tests.regression`. The small cases passed. A defender at minute 15 retained 94.17 with and without a booking. At P = 0.35 and momentum = ?0.10 after five minutes, the score was 65 with no active rules. The tests also cover 45 defender profiles under three configurations, pass accuracy, simultaneous actions, repeated IDs and connected and disconnected graphs.
