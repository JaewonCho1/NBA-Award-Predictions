# NBA Award Predictions - MAE 551/451 Final Project

**Authors:** Jaewon Choi and Kiedis Connell  
**Course:** MAE 551/451 - Applied Machine Learning for Mechanical and Aerospace Engineers  
**Arizona State University, Fall 2026**

GitHub repository: https://github.com/JaewonCho1/NBA-Award-Predictions

## Project overview

This project studies whether regular-season statistics can rank the eventual NBA Most Valuable Player (MVP), Defensive Player of the Year (DPOY), and Rookie of the Year (ROTY) from a realistic pre-vote player pool. The final dataset covers 20 seasons from 2000-01 through 2019-20 and contains 14,214 award-candidate rows.

The main comparison is between:

- a validation-selected single-statistic basketball baseline,
- class-weighted logistic regression, and
- a feedforward neural network implemented in PyTorch.

The experiment is intentionally chronological. Model choices are made with rolling validation on seasons ending in 2013-2017. The final 2017-18, 2018-19, and 2019-20 seasons remain untouched until the final evaluation.

## Main results

Across the nine final award-season tests:

| Model | Top-1 | Top-3 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| Logistic regression | 0.667 | 0.778 | 0.778 | 0.743 |
| Neural-network ensemble | 0.556 | 0.889 | 1.000 | 0.726 |
| Selected simple heuristic | 0.444 | 0.778 | 0.778 | 0.637 |
| Random expectation | 0.008 | 0.024 | 0.039 | 0.040 |

The learned models give very similar aggregate MRR. A paired season bootstrap does not show a statistically clear overall winner between logistic regression and the neural network. The neural network does have the strongest Top-5 coverage: all nine held-out winners are placed within the top five despite candidate pools of hundreds of players for MVP/DPOY and dozens of rookies for ROTY.

ROTY is the most consistent task: both learned models rank Ben Simmons, Luka Doncic, and Ja Morant first in the three final seasons. DPOY remains the most difficult and seed-sensitive task, which is consistent with the limits of season-level defensive statistics.

## Dataset

The model-ready dataset is:

`data/nba_award_full_league_2001_2020.csv`

It contains:

- MVP: 6,591 rows, 20 seasons, 20 winners
- DPOY: 6,591 rows, 20 seasons, 20 winners
- ROTY: 1,032 rows, 20 seasons, 20 winners

Candidate pools are defined before award outcomes are used:

- MVP/DPOY: players with at least half of that season's maximum games played, with a floor of 20 games.
- ROTY: first-year players with at least 20 games.

Award outcomes are used only to create the winner label. Player names, team abbreviations, and voting information are not model inputs.

See `data/DATA_DICTIONARY.md` and `SOURCES.md` for details.

## Features

The learned models use 24 numerical inputs:

`age, G, GS, MP, PTS, TRB, AST, STL, BLK, FG_pct, TP_pct, FT_pct, PER, TS_pct, OWS, DWS, WS, WS48, OBPM, DBPM, BPM, VORP, USG_pct, team_win_pct`

Missing values are median-imputed from the applicable training history only. Standardization is also fitted on training data only inside each chronological fold.

## Repository structure

```text
NBA-Award-Predictions/
  data/
    nba_award_full_league_2001_2020.csv
    DATA_DICTIONARY.md
  src/
    acquire_data.py
    train_models.py
    check_seed_stability.py
    make_figures.py
    generate_report.py
  results/
    v3_*.csv / .json / .txt
  figures/
    v3_*.png
  report/
    MAE551_NBA_Award_Predictions_Full_League_Final_Report.docx
    MAE551_NBA_Award_Predictions_Full_League_Final_Report.pdf
  SOURCES.md
  ORAL_DEFENSE_GUIDE.md
  STRICT_GRADE_FINAL.md
  CHANGELOG_FINAL.md
  SUBMISSION_CHECKLIST.md
  requirements.txt
  README.md
```

## Reproducing the project

Python 3.10+ is recommended. From the project root:

```bash
py -m pip install -r requirements.txt
```

The model-ready CSV is included, so data acquisition is optional. To rebuild it from the external public source:

```bash
py src\acquire_data.py
```

Run the model-selection and final test pipeline:

```bash
py src\train_models.py
```

Run the neural seed-stability audit:

```bash
py src\check_seed_stability.py
```

Regenerate the figures:

```bash
py src\make_figures.py
```

Regenerate the editable report:

```bash
py src\generate_report.py
```

On macOS/Linux, replace `py` with `python3` and use forward slashes.

## Method summary

### Logistic regression

A separate class-weighted logistic-regression model is trained for each award. The inverse regularization strength `C` is selected using rolling validation only.

### Neural network

The neural model is a feedforward multilayer perceptron. For each season it produces one score per eligible candidate, then applies a groupwise softmax over that season. Cross-entropy loss is computed against the one actual winner. Candidate architectures include small, medium, and larger networks with optional dropout and L2 weight decay.

After model selection, the final neural prediction averages five independently initialized models trained on the same 2001-2017 development history. The final 2018-2020 seasons are evaluated only after all choices are fixed.

## Important limitations

- Twenty seasons are a substantial improvement over the original ten-season design, but award prediction still has relatively few independent season groups.
- The games-played eligibility threshold is a reproducible project rule, not an official historical voter-eligibility rule.
- `team_win_pct` is missing for roughly 5% of rows because of historical franchise-code mismatches; these values are imputed from training data without leakage.
- DPOY is only partially represented by season-level metrics such as DWS and DBPM; tracking and matchup data are not consistently available across the entire period.
- Award voting remains partly subjective and can reflect context not captured in numerical features.

## Course connection

The project directly applies material from Bishop & Bishop, *Deep Learning: Foundations and Concepts*, including classification, feedforward neural networks, softmax/cross-entropy, gradient-based optimization, backpropagation, regularization, model capacity, and generalization.
