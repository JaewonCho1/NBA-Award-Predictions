# Dataset Dictionary

File: `nba_award_full_league_2001_2020.csv`

## Dataset scope

The file contains 14,214 award-candidate rows covering season-ending years 2001 through 2020.

| Award | Rows | Seasons | Winners | Candidate-pool range |
|---|---:|---:|---:|---:|
| MVP | 6,591 | 20 | 20 | 310-351 |
| DPOY | 6,591 | 20 | 20 | 310-351 |
| ROTY | 1,032 | 20 | 20 | 39-62 |

MVP and DPOY use the same general eligible player pool for a given season but have different winner labels. ROTY contains first-year players only.

## Candidate construction

- MVP/DPOY: player must have at least `max(20, floor(0.50 * season maximum games played))` games.
- ROTY: first-year player with at least 20 games.
- Exactly one row per award-season is labeled as the winner.
- Final vote rank, vote totals, and vote share are not retained in the model-ready file.

## Columns

| Column | Meaning | Model input? |
|---|---|---|
| `season` | Human-readable season label | No |
| `season_end` | Season-ending calendar year | Split/grouping only |
| `award` | `MVP`, `DPOY`, or `ROTY` | Separate-task grouping only |
| `winner` | 1 for actual award winner, 0 otherwise | Target |
| `player` | Player name | No |
| `position` | Source-listed position | No |
| `age` | Player age | Yes |
| `team` | Team abbreviation | No |
| `is_rookie` | 1 if first observed NBA season in source data | No (pool construction only) |
| `G` | Games played | Yes |
| `GS` | Games started | Yes |
| `MP` | Minutes per game | Yes |
| `PTS` | Points per game | Yes |
| `TRB` | Total rebounds per game | Yes |
| `AST` | Assists per game | Yes |
| `STL` | Steals per game | Yes |
| `BLK` | Blocks per game | Yes |
| `FG_pct` | Field-goal percentage | Yes |
| `TP_pct` | Three-point percentage | Yes |
| `FT_pct` | Free-throw percentage | Yes |
| `PER` | Player Efficiency Rating | Yes |
| `TS_pct` | True shooting percentage | Yes |
| `OWS` | Offensive Win Shares | Yes |
| `DWS` | Defensive Win Shares | Yes |
| `WS` | Win Shares | Yes |
| `WS48` | Win Shares per 48 minutes | Yes |
| `OBPM` | Offensive Box Plus/Minus | Yes |
| `DBPM` | Defensive Box Plus/Minus | Yes |
| `BPM` | Box Plus/Minus | Yes |
| `VORP` | Value Over Replacement Player | Yes |
| `USG_pct` | Usage percentage | Yes |
| `team_win_pct` | Team win percentage | Yes |

## Missing values

`team_win_pct` is missing for about 4.9% of MVP/DPOY rows and 5.2% of ROTY rows because of historical franchise-code mismatches in the public source. Other numerical fields can also contain source-level blanks (for example three-point percentage for players without a recorded value).

The modeling pipeline uses median imputation fitted only on the relevant training history. The final held-out seasons never contribute to imputation or scaling parameters.

Two historical ROTY winners have missing `team_win_pct` in the raw model-ready table:

- 2004-05 Emeka Okafor (CHA)
- 2005-06 Chris Paul (NOK)

These are handled by the same training-only imputation rule rather than manually filling values after seeing the outcomes.
