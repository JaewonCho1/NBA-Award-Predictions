# Strict Final Self-Grade

This is a deliberately demanding self-audit. It is not a prediction or guarantee of the instructor's score.

## Strict rubric

| Category | Maximum | Self-grade | Reason |
|---|---:|---:|---|
| Problem definition and motivation | 8 | 8.0 | Full-league pre-vote ranking question is clear and directly addresses the original proposal. |
| Connection to course concepts | 12 | 12.0 | Classification, logistic regression, feedforward networks, softmax/cross-entropy, backpropagation, Adam, dropout, L2, model capacity, and generalization are applied and explained. |
| Dataset and preprocessing | 12 | 11.5 | Twenty seasons and full candidate pools fix the largest original weaknesses. Small deduction for ~5% team-win missingness and a project-defined eligibility rule. |
| Experimental design | 15 | 14.5 | Expanding-window validation, untouched 2018-2020 test, simple baselines, final fair refits, seed ensemble, and uncertainty analysis are strong. Final test still contains only nine award-season groups. |
| Logistic-regression baseline | 8 | 8.0 | Meaningful class-weighted baseline with chronological hyperparameter selection and coefficient analysis. |
| Neural-network methodology | 12 | 11.5 | Season-level softmax is well matched to the ranking problem; capacity/regularization are tested and final predictions use five seeds. DPOY remains seed-sensitive. |
| Evaluation metrics and statistical reasoning | 10 | 9.5 | Top-K, MRR, percentile rank, PR-AUC/ROC-AUC, analytical random ranking, and bootstrap uncertainty are all used appropriately. Wide intervals remain because the independent test sample is small. |
| Results and interpretation | 8 | 8.0 | Results are reported honestly and no claim is made that the neural network clearly dominates logistic regression. |
| Feature importance and failure analysis | 5 | 5.0 | Award-specific coefficients and concrete MVP/DPOY failure cases are interpreted with appropriate caution. |
| Report quality | 5 | 5.0 | Research-style report is organized, visually checked, directly written, and close to the syllabus's approximate page target. |
| Code quality and reproducibility | 5 | 5.0 | Data acquisition, training, seed audit, figure generation, report generation, requirements, source notes, and model-ready data are included. |
| **Total** | **100** | **98.0** | **Defensible 98-level project under this rubric, not a guaranteed course grade.** |

## Why this is materially stronger than the original submission

The first project ranked a winner among the eventual top five vote-getters and used only ten seasons. The final project instead ranks a pre-vote full eligible pool over twenty seasons. MVP/DPOY test pools contain hundreds of players, and ROTY contains dozens of rookies. It also adds team win percentage, advanced offensive and defensive statistics, rolling time-aware validation, simple statistical baselines, bootstrap uncertainty, and an explicit neural seed-stability audit.

## Remaining deductions a strict professor could still make

1. **Final-test sample size:** only three final seasons per award. Rolling validation provides additional evidence, but the fully untouched test still has nine independent award-season groups.
2. **DPOY representation:** DWS and DBPM do not capture all defensive impact. The selected DPOY neural configuration is also more seed-sensitive than MVP/ROTY.
3. **Eligibility definition:** the games-played threshold is transparent and pre-vote, but it is a project rule rather than an exact historical voter-eligibility rule.
4. **Team win data:** roughly 5% of rows have missing win percentage because of historical franchise-code mismatches. Leakage-safe median imputation is correct, but a perfect team-season join would be preferable.

## Final verdict

**READY TO SUBMIT**, assuming the GitHub repository is updated to this final full-league version and the final report PDF is the one included in this package.
