# Machine Learning and NBA Award Predictions

**Authors:** Jaewon Choi and Kiedis Connell  
**Course:** MAE 551/451 - Applied Machine Learning for Mechanical and Aerospace Engineers  
**Final project, Fall 2026**

**GitHub repository:** [INSERT FINAL GITHUB REPOSITORY URL BEFORE SUBMISSION]

This repository contains a reproducible course project comparing a logistic-regression baseline with feedforward neural networks for ranking finalists for three NBA awards: Most Valuable Player (MVP), Defensive Player of the Year (DPOY), and Rookie of the Year (ROTY).

## Main question

Can regular-season player statistics rank the eventual award winner above the other leading vote-getters in a future season?

The final implementation uses the top five vote-getters for each award in each season from 2010-11 through 2019-20. The chronological split is:

- Training: 2010-11 through 2015-16
- Validation: 2016-17 and 2017-18
- Test: 2018-19 and 2019-20

This split is deliberately chronological. No future season is used to train a model that is evaluated on an earlier season.

## Models

1. **Logistic regression baseline** - scikit-learn logistic regression with balanced class weights. Candidate probability is used as a ranking score.
2. **Feedforward neural network** - PyTorch multilayer perceptron. The network gives each candidate a scalar score, which is converted to a season-level softmax distribution across the five finalists. Cross-entropy is minimized on the actual winner.

The neural-network experiment tests three model capacities, dropout, and L2 weight decay. Hyperparameters are selected using validation seasons only.

## Input features

`age, G, MP, PTS, TRB, AST, STL, BLK, FG_pct, TP_pct, FT_pct, WS, WS48`

Award vote totals, vote share, final voting rank, player name, and team identifier are **not** used as model inputs. Vote information is retained only to define the winner and to analyze model rankings.

## Reproduce the project

From the repository root:

```bash
python src/build_dataset.py
python src/train_models.py
```

The first script writes the processed candidate dataset. The second script performs preprocessing, validation, hyperparameter selection, final held-out evaluation, feature analysis, and figure generation.

## Output files

- `data/nba_award_candidates_2011_2020.csv` - processed modeling dataset
- `results/test_metrics.csv` - held-out metrics
- `results/test_rankings.csv` - model rankings for every test season
- `results/logistic_coefficients.csv` - standardized logistic-regression coefficients
- `results/nn_validation_grid.csv` - neural-network capacity/dropout/weight-decay experiment
- `figures/` - figures used in the report
- `report/MAE551_NBA_Award_Predictions_Final_Report.docx`
- `report/MAE551_NBA_Award_Predictions_Final_Report.pdf`

## Data provenance

The candidate/voting tables and the player statistics contained in those tables originate from Basketball-Reference NBA award pages. The processed CSV records a `source_url` for each row. A public NBA machine-learning repository by gmalim was also used as a reproducibility reference because it documents the same Basketball-Reference data families (regular player data, advanced player data, team data, and award voting data) for 2000-2020.

The final submitted dataset is a compact, manually verified research extract rather than a redistributed copy of that repository.

## Important scope limitation

The original abstract proposed combining player statistics with team performance. The final reproducible model developed here uses the player statistics that are consistently present on the award-voting tables, but does **not** include a team win-percentage feature. This is reported explicitly as a limitation rather than silently filling inconsistent team records. The MVP error analysis strongly suggests that adding team success is a high-value next step.

The candidate set also consists of the top five actual vote-getters. Therefore the study evaluates **winner ranking among serious candidates**, not league-wide candidate discovery. This avoids an extreme approximately one-winner-versus-hundreds imbalance, but introduces retrospective candidate-selection bias.

## Software

See `requirements.txt`. The main libraries are pandas, NumPy, scikit-learn, PyTorch, SciPy, and Matplotlib.
