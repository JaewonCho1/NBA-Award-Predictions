# Project Change Log - Original to Full-League Final

## 1. Candidate population

**Before:** Top five eventual vote-getters per award-season.  
**Final:** Pre-vote eligible full-league pool for MVP/DPOY and all qualifying first-year players for ROTY.

This removes the largest candidate-selection-bias concern in the original project.

## 2. Historical sample

**Before:** 2010-11 through 2019-20 (10 seasons).  
**Final:** 2000-01 through 2019-20 (20 seasons).

Final dataset size: **14,214 award-candidate rows**.

## 3. Feature set

The final project expands the player representation to include:

- PER and true shooting percentage
- offensive/defensive/total Win Shares
- WS/48
- OBPM, DBPM, BPM
- VORP
- usage percentage
- team win percentage

This directly improves the original MVP team-context weakness and DPOY defensive-feature weakness.

## 4. Validation design

**Before:** One 6/2/2 train/validation/test split.  
**Final:** Expanding-window rolling validation for season-ending years 2013-2017, followed by an untouched 2018-2020 final test.

All preprocessing and model selection happen without using the final test seasons.

## 5. Baselines

The original logistic baseline is retained, but the final project also selects simple basketball-statistic baselines using rolling validation:

- MVP: BPM
- DPOY: DBPM
- ROTY: minutes per game

Analytical random-ranking performance is also included.

## 6. Neural-network training

The neural network still uses a feedforward architecture connected directly to course concepts. The final version improves the evaluation by:

- using season-level softmax across the full candidate pool,
- selecting capacity/dropout/weight decay on chronological folds,
- using a separate seed-stability audit,
- refitting final models on the same 2001-2017 development history as logistic regression,
- averaging five final neural seeds.

## 7. Final performance

Across nine untouched award-season groups:

- Logistic regression: Top-1 0.667, MRR 0.743
- Neural network: Top-1 0.556, Top-5 1.000, MRR 0.726
- Selected heuristic: MRR 0.637
- Random expectation: MRR 0.040

The final report does **not** claim that the neural network is generally superior. The paired bootstrap difference between logistic and neural MRR is small and its interval crosses zero.

## 8. Changed conclusions

The original project could only claim success among known finalists. The final project can now say that learned models rank winners very near the top of realistic pre-vote pools containing hundreds of MVP/DPOY candidates and dozens of rookies.

ROTY remains the cleanest result: both learned models rank all three final winners first from full rookie pools.

DPOY remains the hardest task. Richer defensive variables help, but the result is still seed-sensitive and exposes information missing from long-history season-level statistics.

## 9. Writing and report quality

The final report was rewritten to be more direct and easier for the student authors to defend orally. Claims were narrowed to exactly what the experiments support, and the report now includes stronger uncertainty, reproducibility, data-scope, and limitation sections.
