# Final Submission Checklist

## GitHub update

- [ ] Open the local folder currently connected to `https://github.com/JaewonCho1/NBA-Award-Predictions`.
- [ ] Replace the old project contents with the contents of this final project folder.
- [ ] Keep the `.git` folder from the existing local repository if using GitHub Desktop.
- [ ] Confirm GitHub Desktop shows the new/changed files.
- [ ] Commit with a message such as: `Update final project to full-league 20-season study`.
- [ ] Push the commit to `main`.
- [ ] Refresh the GitHub page and confirm the final README appears.

## Files that must be visible on GitHub

- [ ] `README.md`
- [ ] `requirements.txt`
- [ ] `data/nba_award_full_league_2001_2020.csv`
- [ ] `data/DATA_DICTIONARY.md`
- [ ] `src/acquire_data.py`
- [ ] `src/train_models.py`
- [ ] `src/check_seed_stability.py`
- [ ] `src/make_figures.py`
- [ ] `src/generate_report.py`
- [ ] `results/`
- [ ] `figures/`
- [ ] `report/MAE551_NBA_Award_Predictions_Full_League_Final_Report.pdf`
- [ ] `report/MAE551_NBA_Award_Predictions_Full_League_Final_Report.docx`
- [ ] `SOURCES.md`

## Final report checks

- [ ] Authors: Jaewon Choi and Kiedis Connell.
- [ ] GitHub URL is `https://github.com/JaewonCho1/NBA-Award-Predictions`.
- [ ] Report describes the **20-season full-league** experiment, not the old finalist-only experiment.
- [ ] Abstract reports logistic MRR 0.743 and neural MRR 0.726.
- [ ] Report states the neural model puts all nine held-out winners in the Top-5.
- [ ] Report does not claim that the neural network clearly beats logistic regression.
- [ ] Limitations include the three-season-per-award final test, DPOY feature limits, project eligibility rule, and team-win missingness.

## Gradescope / instructor submission

- [ ] Upload `MAE551_NBA_Award_Predictions_Full_League_Final_Report.pdf` to the required final-project submission area.
- [ ] If the instructor requests a repository link separately, submit the GitHub URL.
- [ ] Open the submitted PDF after upload and confirm all pages display correctly.
- [ ] Make sure the public GitHub repository opens in a logged-out/private browser window if public access is expected.

## Oral defense prep

- [ ] Review `ORAL_DEFENSE_GUIDE.md`.
- [ ] Be able to explain why chronological validation is used.
- [ ] Be able to explain softmax and cross-entropy in the season-level neural model.
- [ ] Be able to explain MRR and why ordinary accuracy is misleading.
- [ ] Be able to explain why logistic and neural performance are statistically too close to declare a universal winner.
- [ ] Be able to discuss the 2018-19 MVP and 2019-20 DPOY failure cases.
