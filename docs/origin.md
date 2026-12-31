# Data sources and archived versions

## Events, match sheets and player records

The study uses the 2018 World Cup event records, formations and player registry from the Wyscout collection described by Pappalardo et al. in [A public data set of spatio-temporal match events in soccer competitions](https://doi.org/10.1038/s41597-019-0247-7). The [input manifest](../data/raw.sha256) identifies the three CSV exports used for the article.

One substitution was missing from the match sheet for Korea Republic vs Germany. The [FIFA technical report](https://img.fifa.com/image/upload/evdvpfdkueqrdlbbrrus.pdf#page=124) records the change in minute 79. The archived label has an inconsistent fixture number. Use the match ID, team ID, player IDs and minute when matching this record across files.

## Version history

The temporal release v2-T orders actions by match period and maintains the eligible roster at every completed checkpoint. The frozen v2 membership functions, 17 control rules and context weight of 0.25 determine the published score.

The repository adapts the archived file paths to the module layout. Comments, diagnostics and rule descriptions are in English. The original field keys and provider labels preserve the input contract. The [saved comparison](../data/input.sha256) is optional. The [published CSV digest](../data/dataset.sha256) covers the exact compressed bytes supplied to readers.

## SHA-256 identifiers for the archived research materials

| Artifact | SHA-256 |
| --- | --- |
| Frozen v2-T research archive | `7067c30eb71360f8a426dbff4a9dbb430e1ee3ceedb427b52c41cbc23417cd67` |
| Original v2 engine package | `6616a321476dca609fcdf2b40a2135de145def61a98a7d093eeb2a4fa3badd42` |
| Archived scoring table with 130 fields | `987cac561f209d55f354a39886acec23250bf36f36f6c575bddae8e7859671ab` |
| Truncated-history checks | `e8327458ddfd852c4263d173c7922dc481a5c7368a1e7514527025161700a8c8` |

The release manifest [SHA256SUMS](../SHA256SUMS) covers the present distribution. The dataset and the archived intermediates have distinct hashes because they contain different columns.

## Attribution

The code carries the [Creative Commons Attribution?NonCommercial 4.0 license](../LICENSE). The source data retain their original attribution and terms. When publishing an analysis, cite the accompanying article and the event dataset. Report the Git commit and dataset digest used to obtain the results.
