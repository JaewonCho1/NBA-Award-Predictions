# Data Dictionary

Each row represents one of the top five vote-getters for one award in one NBA season.

| Column | Meaning | Used as model input? |
|---|---|---|
| season | NBA season label | No |
| award | MVP, DPOY, or ROTY | Used only to select separate model |
| rank | Final award voting rank | **No - leakage** |
| player | Player name | No |
| age | Age in season | Yes |
| team | Basketball-Reference team abbreviation | No |
| first_votes | First-place award votes | **No - leakage** |
| points_won | Award voting points | **No - leakage** |
| points_max | Maximum possible voting points | **No - leakage** |
| vote_share | Voting share | **No - leakage**; analysis only |
| G | Games played | Yes |
| MP | Minutes per game | Yes |
| PTS | Points per game | Yes |
| TRB | Rebounds per game | Yes |
| AST | Assists per game | Yes |
| STL | Steals per game | Yes |
| BLK | Blocks per game | Yes |
| FG_pct | Field-goal percentage | Yes |
| TP_pct | Three-point percentage | Yes; missing values median-imputed from training data |
| FT_pct | Free-throw percentage | Yes |
| WS | Win Shares | Yes |
| WS48 | Win Shares per 48 minutes | Yes |
| winner | 1 if rank = 1, else 0 | Target |
| season_end | Calendar year in which the season ended | Split/group identifier |
| source_url | Basketball-Reference award-page URL | No |
