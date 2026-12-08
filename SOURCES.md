# Data and Technical Sources

## Course / theory reference

1. Christopher M. Bishop and Hugh Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024.  
   https://www.bishopbook.com/

This is the main course reference for classification, neural networks, gradient-based optimization, backpropagation, regularization, and generalization.

## NBA statistics source

2. N. Vellanki, `NBA_Stats_and_MVP_Predictor`, public GitHub repository.  
   https://github.com/nvellanki11/NBA_Stats_and_MVP_Predictor

The repository documents and hosts the historical player-season table used by `src/acquire_data.py`. The underlying data are described as the Kaggle dataset `orelsorekml/nba-player-stats-including-mvp-share` and contain Basketball-Reference-derived player statistics, advanced statistics, MVP share, and team win/loss percentage fields.

The acquisition script downloads the public CSV from:

`https://raw.githubusercontent.com/nvellanki11/NBA_Stats_and_MVP_Predictor/main/original_data/NBA_stats_including_MVP.csv`

MVP share is used only to identify the historical MVP winner before the field is removed from the model-ready export. It is never used as a predictor.

## Award-winner labels

3. Basketball-Reference, NBA Most Valuable Player award history.  
   https://www.basketball-reference.com/awards/mvp.html

4. NBA.com, NBA Defensive Player of the Year Award Winners.  
   https://www.nba.com/news/history-defensive-player-of-the-year-winners

5. NBA.com, NBA Rookie of the Year Award Winners.  
   https://www.nba.com/news/history-rookie-of-the-year-winners

DPOY and ROTY winner names are encoded in `src/acquire_data.py` from these award-history sources. One historical naming alias is handled explicitly: the source player table stores Ron Artest under the later name Metta World Peace.

## Software / methodology references

6. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, 12, 2825-2830, 2011.

7. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS 32*, 2019.

8. H. He and E. A. Garcia, "Learning from Imbalanced Data," *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263-1284, 2009.

9. T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, 10(3), e0118432, 2015.

## Data-handling notes

- The final study covers season-ending years 2001-2020.
- MVP/DPOY candidate pools are defined from games played before using award labels.
- ROTY pools contain first-year players with at least 20 games.
- Voting information does not determine who enters the primary candidate pool.
- Outcome fields and identifiers are excluded from model inputs.
- Missing numerical features are imputed only from the training history available in each chronological fold.
