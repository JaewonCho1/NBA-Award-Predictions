# Oral Defense Study Guide

These are the questions most likely to expose whether we understand the project. Answers are intentionally short enough to say out loud.

## 1. What exactly are you predicting?

We rank the eventual MVP, DPOY, or ROTY winner among players who could reasonably have been considered before voting. MVP and DPOY use a full eligible player pool based on games played. ROTY uses first-year players with at least 20 games. The model does not get the eventual top five vote-getters ahead of time.

## 2. Why is the full-league version better than the original top-five version?

The top-five version already used the final voting result to decide who entered the candidate set. That made the task easier and introduced candidate-selection bias. The full-league version defines the pool from regular-season information first, then uses the award outcome only as the label.

## 3. Why did you use a chronological split instead of a random split?

The real use case is predicting a future season from past seasons. A random player split can put the same season's context in both training and testing. Chronological validation prevents future seasons from influencing earlier predictions and is a better test of generalization.

## 4. What are your training, validation, and final test periods?

The final development history is 2000-01 through 2016-17. Model selection uses expanding-window validation on season-ending years 2013-2017, always training only on earlier years. The final untouched test is 2017-18 through 2019-20.

## 5. Why is logistic regression a useful baseline?

It is simple, interpretable, and directly connected to the classification material from class. If a nonlinear neural network cannot clearly outperform it, then the extra model capacity may not be justified by the data.

## 6. What does logistic regression calculate?

It forms a linear score from the standardized features and maps the score through the sigmoid function:

`p(y=1|x) = 1 / (1 + exp(-(w^T x + b)))`.

For this project, the probability is mainly used as a score to rank players within a season.

## 7. Why use class weights for logistic regression?

There is only one winner per season and hundreds of non-winners for MVP/DPOY. Balanced class weights keep the single positive class from being overwhelmed by the much larger negative class during fitting.

## 8. What is different about the neural-network loss?

The neural network does not treat every candidate as an unrelated yes/no example. It produces one raw score per player, then applies softmax across all candidates in that season. Cross-entropy penalizes the model when the actual winner receives low probability. That matches the one-winner-per-season structure.

## 9. What is softmax doing here?

For scores `s_i` in one season:

`p_i = exp(s_i) / sum_j exp(s_j)`.

The probabilities sum to one across that season's eligible players, so the network is learning a relative ranking within the candidate group.

## 10. What does backpropagation do?

Backpropagation applies the chain rule to compute how the loss changes with respect to every weight and bias. Adam then uses those gradients to update the network parameters.

## 11. Why Adam instead of plain gradient descent?

Adam is an adaptive gradient optimizer that is practical for neural-network training. It still uses the gradients produced by backpropagation; it just adjusts the update size using running information about the gradients.

## 12. What does dropout do?

During training, dropout randomly masks part of the hidden activation vector. That makes it harder for the network to depend too strongly on one specific path and can reduce overfitting.

## 13. What does L2 weight decay do?

It discourages unnecessarily large parameter values. Conceptually the objective includes a penalty like `lambda * ||w||^2`. This can reduce variance, especially for a more flexible network.

## 14. Why test different model capacities?

A larger network can model more complicated relationships, but that does not mean it will generalize better. The capacity sweep tests whether the data actually support the extra flexibility instead of assuming deeper is better.

## 15. Why are Top-1 and ordinary accuracy not enough?

A winner ranked second is much closer than a winner ranked 50th, but Top-1 counts both as wrong. We use Top-3, Top-5, and mean reciprocal rank to measure how close the model gets to the correct winner.

## 16. What is mean reciprocal rank?

For each award-season, reciprocal rank is `1 / winner rank`. A winner ranked first gives 1.0, second gives 0.5, fifth gives 0.2. MRR is the average across award-seasons.

## 17. Why is the random MRR only about 0.04 overall?

The full candidate pools are large. MVP and DPOY have around 330 players and ROTY has around 52. Under random ranking, the expected reciprocal rank is the harmonic number divided by the candidate count, so random performance becomes very small.

## 18. What were the main final results?

Across nine untouched award-seasons, logistic regression ranks six winners first and has MRR 0.743. The neural ensemble ranks five winners first, eight in the top three, and all nine in the top five, with MRR 0.726. The selected simple heuristic has MRR 0.637 and random expectation is about 0.040.

## 19. Which learned model is better overall?

We do not claim a clear winner. Logistic regression has slightly higher aggregate MRR and Top-1, while the neural network has better Top-3 and perfect Top-5 coverage. The paired bootstrap interval for their MRR difference crosses zero widely, so the final sample does not support a strong general claim that one is better.

## 20. Why did you average five neural-network seeds for the final prediction?

Neural training depends on random initialization. The separate stability test showed DPOY was especially sensitive to the seed. Averaging five independently initialized final networks reduces the chance that the final result comes from one unusually good or bad initialization.

## 21. Why is DPOY the hardest award?

DWS and DBPM are better than using only steals and blocks, but defense includes positioning, shot deterrence, switching, matchup difficulty, and team scheme. Those are not fully represented by the long-history season-level features. That makes DPOY both harder to predict and more seed-sensitive.

## 22. Why was Giannis ranked poorly by logistic regression for 2019-20 DPOY?

That is a real failure case. The learned linear combination favored Rudy Gobert and other profiles strongly enough that Giannis fell to rank 53. The neural ensemble did better and ranked him fifth. The difference shows that DPOY has unstable feature relationships and that the available defensive representation is incomplete.

## 23. Why did the 2018-19 MVP model still prefer Harden over Giannis even after adding team win percentage?

Harden's statistical season was extreme, especially his 36.1 points per game and strong advanced metrics. Giannis had the stronger team record and won the vote, but team win percentage is only one feature among many. The model disagreement is between two legitimate candidates and shows that award voting is not a deterministic formula.

## 24. Why is ROTY easier in your final test?

The learned models correctly rank Ben Simmons, Luka Doncic, and Ja Morant first from full rookie pools. Rookie value in those seasons is captured well by role, production, efficiency, and availability. The full-league result is stronger evidence than the old five-finalist result because each model chooses from 53-62 rookies.

## 25. What does team win percentage add?

It gives the model direct team-success context, which is particularly relevant for MVP and can also matter for DPOY. It became the largest positive standardized logistic coefficient in the final MVP model.

## 26. Can you interpret logistic coefficients causally?

No. The features are correlated. A positive coefficient means that, holding the other standardized inputs fixed within the fitted linear model, increasing that feature raises the estimated winner log-odds. It does not prove that changing that statistic would cause someone to win the award.

## 27. Why are some logistic coefficients surprising or negative?

Multicollinearity matters. PTS, PER, BPM, Win Shares, minutes, and other features overlap. Once the model controls for all of them simultaneously, an individual coefficient can change sign. We use the coefficients as model-direction evidence, not as causal basketball rules.

## 28. How did you prevent leakage in preprocessing?

Imputation and standardization are fit only on the training seasons inside each chronological fold. Validation and test values are transformed using those already-fitted parameters. Voting outcomes and identity fields are not predictors.

## 29. What are the biggest remaining limitations?

There are still only 20 independent historical seasons per award; the final test has three seasons per award; the games-played eligibility threshold is our reproducible rule rather than an official historical voter rule; team win percentage is missing for about 5% of rows; and DPOY would benefit from richer tracking and matchup data.

## 30. What would you improve next?

First I would build a cleaner team-season table with no franchise-code gaps and add team offensive/defensive rating. Then I would run a modern-era DPOY experiment with richer defensive tracking. I would improve the data before making the neural architecture more complicated.

## 31. Why did you not use a transformer or another advanced architecture?

The inputs are a small tabular vector per player, not a sequence, image, or graph where those architectures have a natural advantage. The course goal is understanding models, not using the most complicated method available. Logistic regression and a feedforward network are appropriate and easier to evaluate honestly here.

## 32. What is the main course takeaway from this project?

Generalization depends on more than model size. The largest improvement came from fixing the experimental design: more seasons, realistic candidate pools, team/defensive features, leakage-safe chronological validation, and simple baselines. A bigger network by itself would not solve a weak data representation.
