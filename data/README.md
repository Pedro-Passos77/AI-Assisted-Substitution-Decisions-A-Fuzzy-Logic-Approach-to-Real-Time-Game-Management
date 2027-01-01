# World Cup 2018 data dictionary

**Version scope.** The table below describes the archived v2-T CSV. Fresh
v2-T.2 builds also include `pagerank` (the unscaled probability). In those
builds `net` equals `pagerank` times the signed technical sum for the match,
team and window, clipped at zero after summation and before lineup and outfield filtering.
The formula using `net` in `raw` still applies. The exported subset can omit
some graph participants, so check the probability sum on the feature table.


[Download the player windows](world_cup_2018.csv.gz) · [Repository overview](../README.md) · [How the tables were joined](consolidate.py)

Each of the 23,523 rows identifies an eligible outfield player on one team at one completed checkpoint. The release contains all 130 fields of the archived scoring table and 73 additional fields. The dictionary follows the physical order of all 203 CSV columns.

**Row key:** `matchId`, `teamId`, `playerId`, `intervalo`. **Decision clock:** `t` is the closing minute. Interval 3 covers [15, 20). An action at exactly 20:00 enters the next window. If a player enters at 63 and stays on the pitch, their first observation closes at 65 with two minutes played. That row and a full five-minute row have equal weight in the running mean.

Read the gzip file directly with pandas or extract it as UTF-8 CSV. The separator is a comma and the decimal mark is a period. Set `float_precision="round_trip"` when comparing floating-point outputs. Identifiers are numeric keys. Uppercase and lowercase names are distinct.

## Which columns can I use at decision time?

- **For match review**, start with the role, current fraction, running mean, change, baseline, rule strengths, score and team rank. See [the case study](../README.md#inspect-brazils-options-at-minute-70).
- **For prospective evaluation**, keep only data that had arrived by the chosen minute. Exclude duration, final winner and scoreline, observed departures, credits, match summaries, future alert outcomes and decline labels. Those fields use later observations. Sample membership and audit metadata describe the experiment. They are unsuitable as predictors of a player's condition.
- **For agreement with the coach**, select the target rows and sum the policy credits. A tie between two leaders gives each half a point if that player leaves. The 380 departures share 357 team checkpoints. The recorded action cannot establish when the coach recognized a problem.
- **For match totals**, take one row per match before adding any match-level counts. Fixture summaries repeat on every player row. A count of outfield windows differs from a count of team decisions, match checkpoints or distinct players.

## Where the columns come from

The published scores provide the primary keys. The exporter adds match and team records, player attributes, clock comparisons, archived scores, substitution records, episode beginnings, decline confirmations and prefix checks. It validates each join against the grain of its source. The player-level file keeps one observation per key. Experiment-wide estimates and one-row-per-policy tables stay in the analysis outputs.

A blank field indicates missing or inapplicable information. For example, a starter has no recorded substitute entry and a player retained until the final whistle has no substitution exit. Missing firing strengths are represented by zero. If the rule list is empty, check the fallback indicator. The neutral rule can also produce a zero adjustment.

For a decline landmark, three consecutive windows must average at least 0.50 on the latest role fraction. Each of the following two observations must be at or below 0.25. Only the first such sequence per player and match is marked, at the second low window. The resulting 284 landmarks are internal response checks.

## Reading the rule strengths

The inputs use overlapping membership functions. A firing strength ranges from zero to one. The 17 executable conditions cover 14 rule families, with two variants each for R08, R10 and R13. See the [rule definitions](../fuzzy_system/rules.py) and [membership knots](../fuzzy_system/membership.csv) for the exact boundaries. A value in a rule column is its activation strength, not a number of score points.


## Match, player and clock

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `matchId` | Integer | 23,523 | Match identifier. |
| `date_utc` | Text | 23,523 | Kickoff date and time in UTC. |
| `teamId` | Integer | 23,523 | Team represented by this player, by ID. |
| `team` | Text | 23,523 | Name of the player's national team. |
| `opponentId` | Integer | 23,523 | Opposing team ID. |
| `opponent` | Text | 23,523 | Opposing national team. |
| `playerId` | Integer | 23,523 | Player ID in the event provider's catalogue. |
| `name` | Text | 23,523 | Player name for display, with Unicode escapes decoded. |
| `role` | Text | 23,523 | Broad playing role used to select the comparison group. |
| `intervalo` | Integer | 23,523 | Zero-based index of the five-minute window. Interval 0 closes at minute 5. |
| `window_start` | Integer | 23,523 | Opening time of the window in nominal match minutes, inclusive. |
| `t` | Integer | 23,523 | Closing time in nominal match minutes. This is the checkpoint used by the viewer. |
| `minutes` | Integer | 23,523 | Nominal minutes since the player entered, before clipping the fuzzy input. |
| `minutes_in_window` | Integer | 23,523 | Time spent on the pitch within this window, from one to five minutes. |
| `window_count` | Integer | 23,523 | Number of eligible observations for the player in this match, including this row. |

## Priority and explanation

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `score` | Number | 23,523 | Published review priority on a 0–100 scale with context weight 0.25. Higher means review sooner. |
| `rank` | Number | 23,523 | Descending team rank at this checkpoint. Tied players receive the average of the positions they occupy. |
| `rules` | Text | 21,020 | Space-separated IDs of the rules that fired. An empty list means no rule fired. |
| `P` | Number | 23,523 | Running mean of the player's eligible role percentiles since entry. Each observed window has equal weight. |
| `D` | Number | 23,523 | Change in P since the preceding eligible observation. Zero at entry. |
| `q` | Number | 23,523 | Role percentile for the current contribution. Rank raw contributions in ascending order across both teams within the same match, role and window. Divide the average tied rank by n. A lone peer receives 0.5. |
| `base` | Number | 23,523 | Priority before the fuzzy adjustment, 100 × (1 − P). |
| `modifier` | Number | 23,523 | Centroid of the aggregated output before applying the context weight. A positive value raises priority. |
| `fallback` | Boolean | 23,523 | True when no rule fired. The engine then uses the baseline and stores a zero modifier. |

## Window contributions and alternative scores

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `age` | Integer | 23,523 | Age in completed years at kickoff. Missing dates of birth default to 25. |
| `g` | Integer | 23,523 | Goals credited to the player in the current window, excluding own goals. |
| `a` | Integer | 23,523 | Assists tagged in this window. |
| `card` | Integer | 23,523 | Yellow card recorded in this window. |
| `linear` | Number | 23,523 | Weighted sum of event counts and selected pass network measures in this window. |
| `net` | Number | 23,523 | Eigenvector centrality in the team's directed pass graph for this window. |
| `raw` | Number | 23,523 | Window contribution before ranking: 0.75 × (0.80 × linear + 0.20 × g) + 0.25 × net. |
| `yellow` | Number | 23,523 | Yellow card status up to this checkpoint. The flag persists after a booking. |
| `goals` | Integer | 23,523 | Goals accumulated across retained windows, used as fuzzy context. |
| `assists` | Integer | 23,523 | Assists accumulated across retained windows, used as fuzzy context. |
| `n` | Number | 23,523 | Number of eligible players in this role across the two teams in this window. |
| `clock` | Text | 23,523 | Time-ordering policy applied to the main observation. |
| `slice` | Number | 23,523 | Priority based on the most recent role percentile, 100 × (1 − q). |
| `no_trend` | Number | 23,523 | Score after removing rules whose conditions use momentum. |
| `no_time` | Number | 23,523 | Score after removing rules whose conditions use momentum or minutes played. |
| `fixed` | Number | 23,523 | Score with the momentum input set to zero. The stable term can still fire. |
| `minutes_only` | Integer | 23,523 | Minutes played used as the comparison value without scaling to 100. |
| `groupsize` | Integer | 23,523 | Number of eligible outfield candidates on this team at this checkpoint. |
| `top` | Boolean | 23,523 | True for each player sharing the highest team priority at this checkpoint. |

## Firing strengths of the 17 rules

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `R01` | Number | 23,523 | High or very high running performance lowers priority. |
| `R02` | Number | 23,523 | Low or very low performance with high minutes. |
| `R03` | Number | 23,523 | Low or very low performance with moderate minutes. |
| `R04` | Number | 23,523 | Defender carrying a yellow card. |
| `R05` | Number | 23,523 | Low or very low performance with a falling running mean. |
| `R06` | Number | 23,523 | High or very high performance with a rising mean. |
| `R07` | Number | 23,523 | Forward with low performance and no goals. |
| `R08a` | Number | 23,523 | Forward with low or medium performance and a falling mean. |
| `R08b` | Number | 23,523 | Forward with low or medium performance and high minutes. |
| `R09` | Number | 23,523 | Midfielder with low performance and no assists. |
| `R10a` | Number | 23,523 | Some goals or some assists. |
| `R10b` | Number | 23,523 | Many goals or many assists. |
| `R11` | Number | 23,523 | Veteran player with high minutes. |
| `R12` | Number | 23,523 | Young player with a goal or assist contribution. |
| `R13a` | Number | 23,523 | Protection for a player in the lower positive goal category. |
| `R13b` | Number | 23,523 | Protection for a player in the higher goal category. |
| `R14` | Number | 23,523 | Stable, medium performance. The consequent is centered on zero. |

## History and alert state

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `panel25` | Boolean | 23,523 | True for the 25-match descriptive subset. These matches also belong to the full set. |
| `current` | Number | 23,523 | Inverse of the latest role percentile. Same policy as slice. |
| `sum` | Number | 23,523 | Running sum of raw contributions for this player in the match. |
| `critical` | Boolean | 23,523 | True when the published priority is strictly greater than 90. |
| `has_rule` | Boolean | 23,523 | At least one rule fired. |
| `active_zero` | Boolean | 23,523 | A rule fired and the absolute modifier is below 1e-8. Distinct from fallback. |
| `entry` | Integer | 23,523 | Entry minute on the nominal clock. A starter enters at zero. |
| `position_rank` | Number | 23,523 | Ascending role rank expressed as q × n. Ties receive an average rank. |
| `medium` | Boolean | 23,523 | P is between 0.35 and 0.65 inclusive. |
| `low_now` | Boolean | 23,523 | Current role percentile q is below 0.35. |
| `low_cum` | Boolean | 23,523 | Running mean P is below 0.35. |
| `slope` | Number | 21,883 | Change in q from the previous observation. Missing in the first window. |
| `lead_state` | Boolean | 23,523 | Average priority rank equals 1. A shared maximum can have an average rank greater than 1. |
| `short_list` | Boolean | 23,523 | Average priority rank is at most 3. |
| `stateful` | Boolean | 23,523 | The preceding player observation exceeded 90. False on the first observation. |
| `episode` | Boolean | 23,523 | First observation above 90 after entry or after a score at or below 90. |

## Context weight sweep

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `a0` | Number | 23,523 | Priority with the context weight set to 0. Each scenario uses the same recorded inputs. |
| `a0.1` | Number | 23,523 | Priority with the context weight set to 0.1. Each scenario uses the same recorded inputs. |
| `a0.25` | Number | 23,523 | Priority with the context weight set to 0.25. Each scenario uses the same recorded inputs. |
| `a0.5` | Number | 23,523 | Priority with the context weight set to 0.5. Each scenario uses the same recorded inputs. |
| `a0.75` | Number | 23,523 | Priority with the context weight set to 0.75. Each scenario uses the same recorded inputs. |
| `a1.0` | Number | 23,523 | Priority with the context weight set to 1.0. Each scenario uses the same recorded inputs. |

## Team rank under alternative policies

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `rank_score` | Number | 23,523 | Mean descending team rank for the published policy. |
| `top_score` | Boolean | 23,523 | Membership in the leading set, including ties, for the published policy. |
| `rank_base` | Number | 23,523 | Mean descending team rank for the inverse running mean. |
| `top_base` | Boolean | 23,523 | Membership in the leading set, including ties, for the inverse running mean. |
| `rank_current` | Number | 23,523 | Mean descending team rank for the latest window only. |
| `top_current` | Boolean | 23,523 | Membership in the leading set, including ties, for the latest window only. |
| `rank_no_trend` | Number | 23,523 | Mean descending team rank for the policy without trend rules. |
| `top_no_trend` | Boolean | 23,523 | Membership in the leading set, including ties, for the policy without trend rules. |
| `rank_no_time` | Number | 23,523 | Mean descending team rank for the policy without time and trend rules. |
| `top_no_time` | Boolean | 23,523 | Membership in the leading set, including ties, for the policy without time and trend rules. |
| `rank_fixed` | Number | 23,523 | Mean descending team rank for the policy with momentum fixed at zero. |
| `top_fixed` | Boolean | 23,523 | Membership in the leading set, including ties, for the policy with momentum fixed at zero. |
| `rank_minutes_only` | Number | 23,523 | Mean descending team rank for minutes played only. |
| `top_minutes_only` | Boolean | 23,523 | Membership in the leading set, including ties, for minutes played only. |
| `rank_a0` | Number | 23,523 | Mean descending team rank for context weight 0. |
| `top_a0` | Boolean | 23,523 | Membership in the leading set, including ties, for context weight 0. |
| `rank_a0.1` | Number | 23,523 | Mean descending team rank for context weight 0.1. |
| `top_a0.1` | Boolean | 23,523 | Membership in the leading set, including ties, for context weight 0.1. |
| `rank_a0.25` | Number | 23,523 | Mean descending team rank for context weight 0.25. |
| `top_a0.25` | Boolean | 23,523 | Membership in the leading set, including ties, for context weight 0.25. |
| `rank_a0.5` | Number | 23,523 | Mean descending team rank for context weight 0.5. |
| `top_a0.5` | Boolean | 23,523 | Membership in the leading set, including ties, for context weight 0.5. |
| `rank_a0.75` | Number | 23,523 | Mean descending team rank for context weight 0.75. |
| `top_a0.75` | Boolean | 23,523 | Membership in the leading set, including ties, for context weight 0.75. |
| `rank_a1.0` | Number | 23,523 | Mean descending team rank for context weight 1.0. |
| `top_a1.0` | Boolean | 23,523 | Membership in the leading set, including ties, for context weight 1.0. |

## Card contrast and match context

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `card_effect` | Number | 23,523 | Priority with the yellow-card input on minus priority with it off. Other inputs remain fixed. |
| `side` | Text | 23,523 | Team side recorded on the match sheet. The tournament was played at a host venue. |
| `venue` | Text | 23,523 | Match venue. |
| `duration` | Text | 23,523 | Duration category from the final match record. This can reveal extra time. |
| `gameweek` | Integer | 23,523 | Competition matchday as recorded in the fixture file. |
| `group` | Text | 17,189 | Group at the group stage. Empty in knockout matches. |
| `foot` | Text | 23,523 | Preferred foot in the player registry. |
| `height` | Integer | 23,523 | Listed height in centimetres. |
| `weight` | Integer | 23,523 | Listed weight in kilograms. |
| `firstName` | Text | 23,523 | Given name in the registry. |
| `lastName` | Text | 23,523 | Family name in the registry. |

## Checks on event availability

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `audit_prefix_size` | Integer | 23,523 | Number of released match events in the history available at this checkpoint. |
| `audit_block_events` | Integer | 23,523 | Event count in the newly released five-minute block. |
| `audit_players` | Integer | 23,523 | Eligible outfield players checked at this match checkpoint, across both teams. |
| `audit_variables` | Integer | 23,523 | Number of numerical inputs and outputs compared in the prefix check. |
| `audit_max_abs_diff` | Number | 23,523 | Largest absolute difference between the truncated replay and the stored results at this clock time. |
| `clock_ordered` | Number | 23,523 | Priority with events in period order, the convention used for the published score. |
| `clock_nominal` | Number | 23,523 | Priority using the nominal-clock comparison with the same participation policy. |
| `clock_difference` | Number | 23,523 | Ordered priority minus nominal-clock priority. |

## Entry and position indicators

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `replaced_id` | Number | 1,708 | ID of the player replaced when this substitute entered. |
| `sub_entry_minute` | Number | 1,708 | Recorded minute at which this substitute came on. Empty for starters. |
| `sub_entry_source` | Text | 1,708 | Source of the incoming substitution record. |
| `is_Defender` | Integer | 23,523 | Player is classified as a defender. |
| `is_Forward` | Integer | 23,523 | Player is classified as a forward. |
| `is_Midfielder` | Integer | 23,523 | Player is classified as a midfielder. |

## Final results and departure labels

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `winner` | Integer | 23,523 | ID of the match winner in the fixture record. Zero denotes a draw. |
| `match_label` | Text | 23,523 | Fixture label including the final result. |
| `target` | Boolean | 23,523 | True for the outgoing player at the last eligible checkpoint strictly before the recorded change. |
| `target_minute` | Number | 380 | Minute of the substitution associated with this target observation. |
| `target_in_id` | Number | 380 | ID of the incoming player for this target observation. |
| `target_source` | Text | 380 | Source of the change associated with this target observation. |
| `exit_minute` | Number | 5,290 | Minute of the player's later substitution, repeated along the observed trajectory. |
| `replacement_id` | Number | 5,290 | ID of the player who later replaced this player. |
| `exit_source` | Text | 5,290 | Source for the player's later departure. |
| `reference_v2` | Number | 23,523 | Saved v2 priority for the same player and window. Available only when the comparison table accompanies the replay. |

## Agreement with the outgoing player

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `credit_score` | Number | 23,523 | Top-choice credit, split across tied leaders, for the published policy. |
| `paired_score` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for the published policy. |
| `credit_base` | Number | 23,523 | Top-choice credit, split across tied leaders, for the inverse running mean. |
| `paired_base` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for the inverse running mean. |
| `credit_current` | Number | 23,523 | Top-choice credit, split across tied leaders, for the latest window only. |
| `paired_current` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for the latest window only. |
| `credit_no_trend` | Number | 23,523 | Top-choice credit, split across tied leaders, for the policy without trend rules. |
| `paired_no_trend` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for the policy without trend rules. |
| `credit_no_time` | Number | 23,523 | Top-choice credit, split across tied leaders, for the policy without time and trend rules. |
| `paired_no_time` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for the policy without time and trend rules. |
| `credit_fixed` | Number | 23,523 | Top-choice credit, split across tied leaders, for the policy with momentum fixed at zero. |
| `paired_fixed` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for the policy with momentum fixed at zero. |
| `credit_minutes_only` | Number | 23,523 | Top-choice credit, split across tied leaders, for minutes played only. |
| `paired_minutes_only` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for minutes played only. |
| `credit_a0` | Number | 23,523 | Top-choice credit, split across tied leaders, for context weight 0. |
| `paired_a0` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for context weight 0. |
| `credit_a0.1` | Number | 23,523 | Top-choice credit, split across tied leaders, for context weight 0.1. |
| `paired_a0.1` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for context weight 0.1. |
| `credit_a0.25` | Number | 23,523 | Top-choice credit, split across tied leaders, for context weight 0.25. |
| `paired_a0.25` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for context weight 0.25. |
| `credit_a0.5` | Number | 23,523 | Top-choice credit, split across tied leaders, for context weight 0.5. |
| `paired_a0.5` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for context weight 0.5. |
| `credit_a0.75` | Number | 23,523 | Top-choice credit, split across tied leaders, for context weight 0.75. |
| `paired_a0.75` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for context weight 0.75. |
| `credit_a1.0` | Number | 23,523 | Top-choice credit, split across tied leaders, for context weight 1.0. |
| `paired_a1.0` | Number | 23,523 | Expected credit for a uniform draw from the same eligible set for context weight 1.0. |

## Retrospective match summaries and alert timing

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `match_players` | Integer | 23,523 | Distinct outfield players observed in this match. |
| `match_rows` | Integer | 23,523 | Number of eligible player-window rows in this match. |
| `match_mean` | Number | 23,523 | Mean published score for the match. |
| `match_sd` | Number | 23,523 | Standard deviation of the match scores. |
| `match_median` | Number | 23,523 | Median of the match scores. |
| `match_p10` | Number | 23,523 | Tenth percentile of the match scores. |
| `match_p90` | Number | 23,523 | Ninetieth percentile of the match scores. |
| `match_above90` | Integer | 23,523 | Number of player windows above 90. |
| `match_spells` | Integer | 23,523 | Number of alert episodes starting in this match. |
| `match_uncovered` | Integer | 23,523 | Player windows in which no rule fired. |
| `match_pre_exit` | Integer | 23,523 | Eligible recorded departures with a preceding checkpoint. |
| `match_rate` | Number | 23,523 | Share of player windows with priority above 90. |
| `gap` | Number | 64 | Minutes from the start of the alert episode to the later recorded exit. Empty if no exit was recorded. |
| `followed_10` | Boolean | 231 | Whether the player left within ten minutes of the episode onset. Populated only at episode starts. |

## First sustained decline

| Column | Type | Nonempty rows | Meaning |
| --- | --- | ---: | --- |
| `decline_player` | Text | 284 | Name as stored in the decline ledger. |
| `decline_previous` | Number | 284 | Mean role percentile in the three reference windows. |
| `decline_last` | Number | 284 | Role percentile in the second low window. |
| `decline_p` | Number | 284 | Running mean at confirmation of the decline. |
| `decline_score` | Number | 284 | Published score at confirmation. |
| `decline_score_delta` | Number | 284 | Change from the last window before the decline to confirmation for the published policy. |
| `decline_score_90` | Boolean | 284 | Priority above 90 at confirmation for the published policy. |
| `decline_score_rise` | Boolean | 284 | Increase exceeding 0.000001 points over the two low windows for the published policy. |
| `decline_base_delta` | Number | 284 | Change from the last window before the decline to confirmation for the inverse running mean. |
| `decline_base_90` | Boolean | 284 | Priority above 90 at confirmation for the inverse running mean. |
| `decline_base_rise` | Boolean | 284 | Increase exceeding 0.000001 points over the two low windows for the inverse running mean. |
| `decline_current_delta` | Number | 284 | Change from the last window before the decline to confirmation for the latest window only. |
| `decline_current_90` | Boolean | 284 | Priority above 90 at confirmation for the latest window only. |
| `decline_current_rise` | Boolean | 284 | Increase exceeding 0.000001 points over the two low windows for the latest window only. |
| `decline_no_trend_delta` | Number | 284 | Change from the last window before the decline to confirmation for the policy without trend rules. |
| `decline_no_trend_90` | Boolean | 284 | Priority above 90 at confirmation for the policy without trend rules. |
| `decline_no_trend_rise` | Boolean | 284 | Increase exceeding 0.000001 points over the two low windows for the policy without trend rules. |
| `decline_no_time_delta` | Number | 284 | Change from the last window before the decline to confirmation for the policy without time and trend rules. |
| `decline_no_time_90` | Boolean | 284 | Priority above 90 at confirmation for the policy without time and trend rules. |
| `decline_no_time_rise` | Boolean | 284 | Increase exceeding 0.000001 points over the two low windows for the policy without time and trend rules. |
