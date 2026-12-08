from pathlib import Path
import json
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'; F=ROOT/'figures'; D=ROOT/'data'
OUT=ROOT/'report'/'MAE551_NBA_Award_Predictions_Full_League_Final_Report.docx'
metrics=pd.read_csv(R/'v3_test_metrics.csv')
agg=pd.read_csv(R/'v3_aggregate_test_metrics.csv')
rankings=pd.read_csv(R/'v3_test_rankings.csv')
coef=pd.read_csv(R/'v3_logistic_coefficients.csv')
rolling=pd.read_csv(R/'v3_rolling_selected_metrics.csv')
seedstab=pd.read_csv(R/'v3_nn_seed_stability.csv')
data=pd.read_csv(D/'nba_award_full_league_2001_2020.csv')
with open(R/'v3_selected_configs.json') as f: configs=json.load(f)

# Paired bootstrap differences across the same nine held-out award-seasons.
rng=np.random.default_rng(42)
def paired_diff(a,b,B=20000):
    aa=rankings[rankings.model==a].set_index(['award','season_end']).mrr
    bb=rankings[rankings.model==b].set_index(['award','season_end']).mrr
    d=(aa-bb).dropna().to_numpy(float)
    sims=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(B)])
    return float(d.mean()),float(np.quantile(sims,.025)),float(np.quantile(sims,.975))
log_nn=paired_diff('Logistic regression','Neural network')

# heuristic labels differ by award; align them manually.
h=rankings[rankings.model.str.startswith('Heuristic ')].set_index(['award','season_end']).mrr
for_model={}
for m in ['Logistic regression','Neural network']:
    s=rankings[rankings.model==m].set_index(['award','season_end']).mrr
    d=(s-h).dropna().to_numpy(float); sims=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(20000)])
    for_model[m]=(float(d.mean()),float(np.quantile(sims,.025)),float(np.quantile(sims,.975)))


def shade(cell,fill='EDEDED'):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)

def set_cell_text(cell,text,size=8.2,bold=False):
    cell.text=str(text)
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for p in cell.paragraphs:
        p.paragraph_format.space_after=Pt(0)
        for r in p.runs:
            r.font.name='Times New Roman'; r._element.rPr.rFonts.set(qn('w:ascii'),'Times New Roman'); r._element.rPr.rFonts.set(qn('w:hAnsi'),'Times New Roman')
            r.font.size=Pt(size); r.bold=bold

def page_number(p):
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=p.add_run(); a=OxmlElement('w:fldChar'); a.set(qn('w:fldCharType'),'begin')
    b=OxmlElement('w:instrText'); b.set(qn('xml:space'),'preserve'); b.text=' PAGE '
    c=OxmlElement('w:fldChar'); c.set(qn('w:fldCharType'),'end'); run._r.extend([a,b,c])

def add_table(doc,headers,rows,font=8.0,widths=None):
    t=doc.add_table(rows=1,cols=len(headers)); t.style='Table Grid'; t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=True
    for i,h in enumerate(headers):
        set_cell_text(t.rows[0].cells[i],h,font,True); shade(t.rows[0].cells[i])
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row): set_cell_text(cells[i],v,font,False)
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(1)
    return t

def fig(doc,name,caption,width=6.0):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(1)
    p.add_run().add_picture(str(F/name),width=Inches(width))
    cp=doc.add_paragraph(); cp.alignment=WD_ALIGN_PARAGRAPH.CENTER; cp.paragraph_format.space_after=Pt(5)
    r=cp.add_run(caption); r.italic=True; r.font.name='Times New Roman'; r.font.size=Pt(9)

def eq(doc,text):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(5)
    r=p.add_run(text); r.font.name='Cambria Math'; r.font.size=Pt(11)

def body(doc,text):
    p=doc.add_paragraph(style='Body Text'); p.add_run(text); return p

def bullet(doc,text):
    p=doc.add_paragraph(style='List Bullet'); p.add_run(text); return p

def h(doc,text,level=1): return doc.add_heading(text,level=level)

# Document setup
doc=Document(); sec=doc.sections[0]
sec.top_margin=Inches(.70); sec.bottom_margin=Inches(.65); sec.left_margin=Inches(.80); sec.right_margin=Inches(.80)
styles=doc.styles
for st in ['Normal','Body Text']:
    styles[st].font.name='Times New Roman'; styles[st].font.size=Pt(10.3)
styles['Body Text'].paragraph_format.space_after=Pt(5); styles['Body Text'].paragraph_format.line_spacing=1.04
for st in ['Title','Heading 1','Heading 2','Heading 3']: styles[st].font.name='Times New Roman'
styles['Heading 1'].font.size=Pt(14); styles['Heading 1'].font.bold=True; styles['Heading 1'].paragraph_format.space_before=Pt(8); styles['Heading 1'].paragraph_format.space_after=Pt(3)
styles['Heading 2'].font.size=Pt(12); styles['Heading 2'].font.bold=True; styles['Heading 2'].paragraph_format.space_before=Pt(6); styles['Heading 2'].paragraph_format.space_after=Pt(2)
for s in doc.sections: page_number(s.footer.paragraphs[0])

# Title page
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(95)
r=p.add_run('Machine Learning and NBA Award Predictions'); r.bold=True; r.font.size=Pt(22); r.font.name='Times New Roman'
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('Full-League Historical Ranking Study'); r.italic=True; r.font.size=Pt(14)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run('MAE 551/451 - Applied Machine Learning for Mechanical and Aerospace Engineers').font.size=Pt(11.5)
for txt in ['Jaewon Choi and Kiedis Connell','Arizona State University','Fall 2026','Instructor: Dr. Houlong Zhuang']:
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run(txt).font.size=Pt(11)
doc.add_paragraph('\n\n')
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=p.add_run('Final Project Report'); rr.bold=True; rr.font.size=Pt(14)
doc.add_page_break()

h(doc,'Abstract',1)
body(doc,"This project tests whether regular-season statistics can identify the NBA Most Valuable Player (MVP), Defensive Player of the Year (DPOY), and Rookie of the Year (ROTY) from a realistic pre-vote player pool. The final dataset covers 20 seasons from 2000-01 through 2019-20. For MVP and DPOY, each season contains roughly 310-351 players who passed a games-played eligibility filter; ROTY contains 39-62 first-year players per season. In total, the three award tasks contain 14,214 award-candidate rows. Award outcomes are used only as labels. Player identity, team identity, and voting information are not model inputs.")
body(doc,"We compare three levels of complexity: a simple basketball-statistic ranking, class-weighted logistic regression, and a feedforward neural network implemented in PyTorch. Model choices are made with rolling chronological validation on seasons ending in 2013-2017. The final 2017-18, 2018-19, and 2019-20 seasons are untouched until testing. The neural network uses a season-level softmax and cross-entropy loss so it learns one winner among the full eligible pool. Both learned models are refit on the same 2001-2017 development history before final testing, and the final neural prediction averages five random initializations.")
body(doc,"Across nine held-out award-season cases, logistic regression ranks the winner first in six cases and has aggregate MRR = 0.743. The neural ensemble ranks the winner first in five cases, places eight of nine winners in the top three, and places all nine in the top five, with aggregate MRR = 0.726. The selected simple heuristics reach MRR = 0.637, while random ranking has expected MRR = 0.040. A paired season bootstrap gives a logistic-minus-neural MRR difference of only 0.017 with a wide interval crossing zero, so the results do not support a strong claim that one learned model is generally better. The main result is that both learned models can narrow a full NBA player pool to a very small set of plausible winners, while MVP and DPOY errors still show the importance of team context, defensive measurement, and voter judgment.")

h(doc,'1. Introduction',1)
body(doc,"NBA awards are a useful machine-learning problem because most inputs are numerical, but the final label comes from human voting. A player can lead the league in a statistic and still lose because voters also consider team success, defense, games played, role, and season context. That makes the problem a good way to test both prediction and model limitations.")
body(doc,"Our original proposal was to compare feedforward neural networks with a simpler logistic-regression baseline. That matches the course material in Bishop and Bishop: classification, deep neural networks, gradient descent, backpropagation, regularization, and generalization [1]. The final version keeps those ideas but makes the data and evaluation more realistic. Instead of giving the models the eventual top five vote-getters, the primary experiment starts from a pre-vote eligible pool covering the full league.")
body(doc,"The main research question is: using only regular-season player and team-performance statistics available before award voting, can a model rank the eventual winner near the top of a future season's eligible pool? We also ask whether a neural network improves on logistic regression, whether either learned model improves on a simple basketball statistic, and whether the important features differ across MVP, DPOY, and ROTY.")
fig(doc,'v3_workflow.png','Figure 1. End-to-end full-league workflow. Voting outcomes are used to create labels, not to select the primary candidate pool.',6.5)

h(doc,'2. Course Concepts and Model Formulation',1)
h(doc,'2.1 Logistic regression',2)
body(doc,"Logistic regression is our interpretable baseline. After preprocessing, it creates a linear score from the standardized inputs and maps that score through the sigmoid function. Balanced class weights are used because there is only one winner among hundreds of eligible players for MVP and DPOY.")
eq(doc,'p(y = 1 | x) = 1 / (1 + exp(-(w^T x + b)))')
body(doc,"The model is intentionally simple. Its log-odds are linear in the inputs, so it gives us a clear test of whether a nonlinear neural network is actually needed. The inverse regularization strength C is selected only from rolling validation seasons.")

h(doc,'2.2 Feedforward neural network',2)
body(doc,"The neural model follows the feedforward computation used in Chapters 6-9 of the course text [1]. Each hidden layer applies a linear transformation followed by a ReLU activation. Depending on the selected configuration, dropout and L2 weight decay are added to reduce overfitting.")
eq(doc,'h_l = ReLU(W_l h_(l-1) + b_l)')
body(doc,"The final layer gives one raw score to every eligible player in an award-season. We apply softmax within that season, not across unrelated seasons. If there are N eligible players and s_i is player i's score, the normalized winner probability is")
eq(doc,'p_i = exp(s_i) / sum_(j=1)^N exp(s_j)')
body(doc,"The loss is the negative log-probability assigned to the actual winner. Backpropagation computes the gradient of that loss with respect to every network weight, and Adam uses those gradients to update the model.")
eq(doc,'L_season = -log(p_winner)')
body(doc,"This groupwise formulation matches the real question better than treating hundreds of player rows as unrelated yes/no examples: the model must decide which player should be ranked highest within each season.")

h(doc,'2.3 Ranking metrics',2)
body(doc,"Raw classification accuracy would be misleading in a league-wide task because almost every player is a non-winner. We therefore focus on ranking. Top-1 asks whether the winner is ranked first, Top-3 and Top-5 measure whether the winner reaches a short list, and mean reciprocal rank (MRR) rewards near-misses.")
eq(doc,'MRR = (1 / S) sum_s (1 / r_s)')
body(doc,"A first-place winner contributes 1.0, second contributes 0.5, fifth contributes 0.2, and a winner ranked 50th contributes only 0.02. We also report ROC-AUC, precision-recall AUC, and percentile rank as supporting measures. Precision-recall analysis is especially useful when positives are rare [8,9].")

h(doc,'3. Data Sources and Dataset Construction',1)
h(doc,'3.1 Historical player-season source',2)
body(doc,"The player-season table comes from the public NBA_Stats_and_MVP_Predictor repository, which documents a Kaggle dataset containing NBA player statistics and MVP voting information [3]. The source includes standard box-score statistics, Basketball-Reference-style advanced statistics, and team win percentage for seasons through 2020. We use seasons ending in 2001-2020 so that all three award tasks have a consistent 20-season window.")
body(doc,"MVP winners are identified from the source MVP voting field before that field is removed. DPOY and ROTY winner labels are checked against NBA award-history pages [4,5]. The final model-ready CSV does not contain MVP vote share, vote rank, vote totals, or any other voting variable.")

h(doc,'3.2 Pre-vote candidate pools',2)
body(doc,"The biggest change from the earlier version is candidate construction. MVP and DPOY use all players who appeared in at least half of the maximum games played in that season, with a floor of 20 games. This is a project eligibility rule, not an official NBA award rule. Its purpose is to remove very small-sample players without using any voting result. ROTY includes first-year players with at least 20 games. Rookie status is determined from each player's first observed NBA season in the source history.")
body(doc,"This produces 6,591 MVP rows, 6,591 DPOY rows, and 1,032 ROTY rows. Because MVP and DPOY are separate prediction tasks, the same player-season can appear once in each award table. The 14,214 rows should therefore not be interpreted as 14,214 independent seasons; the true historical unit is the award-season, with 20 seasons for each award.")
fig(doc,'v3_candidate_pool_sizes.png','Figure 2. Size of the primary pre-vote candidate pool by season. MVP and DPOY typically contain more than 300 eligible players; ROTY contains roughly 40-60 rookies.',6.2)

h(doc,'3.3 Features and leakage control',2)
body(doc,"The final numerical feature set contains 24 variables. It includes availability and role (age, games, starts, minutes), box-score production, shooting percentages, advanced value statistics, defensive statistics, usage, and team win percentage. Player name, team abbreviation, rookie flag, and award label are kept only as metadata or labels and are not part of the numerical feature matrix.")
rows=[
['Availability / role','age, G, GS, MP'],
['Box score','PTS, TRB, AST, STL, BLK'],
['Shooting','FG%, 3P%, FT%, TS%'],
['Advanced value','PER, OWS, DWS, WS, WS/48, OBPM, DBPM, BPM, VORP, USG%'],
['Team context','team win percentage']]
add_table(doc,['Feature group','Variables'],rows,font=8.4)
body(doc,"All missing values are handled inside the training fold. The imputer uses the training median, and StandardScaler is fitted only on the training rows before being applied to validation or test rows. Team win percentage is missing in about 5% of rows because several historical franchise abbreviations in the public source do not match its team-record join. The winners are still correctly labeled; missing team values are imputed using the same training-only rule rather than filled with future-season information.")
eq(doc,"x' = (x - mean_train) / standard_deviation_train")
fig(doc,'v3_team_win_missingness.png','Figure 3. Missing team win-percentage rate in the model-ready rows. These values are median-imputed inside each training fold.',5.4)

h(doc,'4. Experimental Design',1)
h(doc,'4.1 Chronological model selection',2)
body(doc,"Randomly splitting player rows would mix the same historical environment across train and test and would not match the way the model would be used. We therefore split by season. Seasons ending in 2001-2017 form the development history. Model selection uses five expanding-window validation years ending in 2013, 2014, 2015, 2016, and 2017. The final seasons ending in 2018, 2019, and 2020 are untouched until all choices are fixed.")
fig(doc,'v3_time_design.png','Figure 4. Chronological design. Rolling validation uses only earlier seasons; 2018-2020 are reserved for final testing.',6.6)
body(doc,"For example, the 2015 validation fold trains only on seasons before 2015. Its imputer, scaler, logistic coefficients, and neural-network weights are all fit without looking at 2015 or any later season. This same rule is repeated for every validation year.")

h(doc,'4.2 Baselines and model selection',2)
body(doc,"Each award has a small set of basketball heuristics chosen before final testing. MVP compares points, Win Shares, WS/48, PER, BPM, VORP, and team win percentage. DPOY compares DWS, DBPM, blocks, steals, team win percentage, WS/48, and BPM. ROTY compares points, Win Shares, WS/48, PER, BPM, VORP, and minutes. The selected heuristic is the one with the highest average rolling-validation MRR, so the final test is not used to pick the best statistic.")
body(doc,"Logistic regression selects C from a compact grid. The neural search compares four course-level architectures: a 16-unit small network without regularization, the same small network with dropout and L2, a 32-16 network with dropout and L2, and a 64-32-16 network with dropout and L2. The search is intentionally small because a large hyperparameter grid could overfit the validation seasons.")
selrows=[]
roll_summary=rolling.groupby(['award','model']).mrr.mean().reset_index()
for a in ['MVP','DPOY','ROTY']:
    c=configs[a]
    lm=float(roll_summary[(roll_summary.award==a)&(roll_summary.model=='Logistic regression')].mrr.iloc[0])
    nm=float(roll_summary[(roll_summary.award==a)&(roll_summary.model=='Neural network')].mrr.iloc[0])
    selrows.append([a,c['heuristic'],c['logistic_C'],c['capacity'],c['hidden'],c['dropout'],c['weight_decay'],f'{lm:.3f}',f'{nm:.3f}'])
doc.add_page_break()
add_table(doc,['Award','Heuristic','C','NN config','Hidden','Dropout','L2','Log val MRR','NN val MRR'],selrows,font=7.2)

h(doc,'4.3 Fair final refit and seed handling',2)
body(doc,"After selection, both learned model families are given the same development history. Logistic regression is refit on all 2001-2017 rows. For the neural network, the median best epoch observed during rolling validation is fixed, a fresh model is initialized, and the model is trained on all 2001-2017 rows for that many epochs. Five independently initialized final networks are averaged for the held-out prediction.")
body(doc,"We also repeated the selected neural configuration across three seeds on the rolling folds as a stability check. MVP is completely stable across those seeds, and ROTY remains strong. DPOY is much more seed-sensitive: its rolling MRR ranges from 0.402 to 0.767 when averaged by seed. We keep this result in the report because it is evidence that DPOY is the least stable task, not something that should be hidden by reporting only the best initialization.")

h(doc,'4.4 Random expectation and uncertainty',2)
body(doc,"Random ranking is computed analytically for each candidate-pool size. With roughly 330 MVP or DPOY candidates, random Top-1 accuracy is about 0.3%, not 20% as it was in the old five-candidate experiment. The expected random reciprocal rank for N candidates is the Nth harmonic number divided by N.")
eq(doc,'E[random RR] = H_N / N')
body(doc,"For the final nine award-season groups we bootstrap seasons to show uncertainty in aggregate ranking metrics. We also use paired bootstrap differences because logistic regression, the neural network, and the heuristic are evaluated on the exact same award-seasons.")

h(doc,'5. Results',1)
h(doc,'5.1 Rolling validation',2)
rv=rolling[rolling.model.isin(['Logistic regression','Neural network'])].groupby(['val_year','model']).mrr.mean().reset_index()
body(doc,"The rolling folds show that both learned approaches can rank winners from large candidate pools before the final test is opened. MVP is especially stable in validation: the selected neural configuration ranks the winner first in every 2013-2017 validation season, while logistic regression averages MRR = 0.850. DPOY is less stable, and ROTY is strong for both models.")
fig(doc,'v3_rolling_validation.png','Figure 5. Mean rolling-validation MRR across the three awards for the selected learned models.',6.1)

doc.add_page_break()
h(doc,'5.2 Final held-out performance',2)
rows=[]
for a in ['MVP','DPOY','ROTY']:
    g=metrics[metrics.award==a]
    for model in ['Random expectation']:
        r=g[g.model==model].iloc[0]; rows.append([a,'Random',f'{r.top1:.3f}',f'{r.top3:.3f}',f'{r.top5:.3f}',f'{r.mrr:.3f}',f'{r.percentile_rank:.3f}'])
    hr=g[g.model.str.startswith('Heuristic ')].iloc[0]; rows.append([a,hr.model.replace('Heuristic ',''),f'{hr.top1:.3f}',f'{hr.top3:.3f}',f'{hr.top5:.3f}',f'{hr.mrr:.3f}',f'{hr.percentile_rank:.3f}'])
    for model in ['Logistic regression','Neural network']:
        r=g[g.model==model].iloc[0]; rows.append([a,model,f'{r.top1:.3f}',f'{r.top3:.3f}',f'{r.top5:.3f}',f'{r.mrr:.3f}',f'{r.percentile_rank:.3f}'])
add_table(doc,['Award','Method','Top-1','Top-3','Top-5','MRR','Percentile rank'],rows,font=7.4)
body(doc,"The full-league test is much harder than the original top-five problem, but the learned models still move the winner close to the top. Across nine held-out award-seasons, logistic regression ranks six winners first. The neural ensemble ranks five first, eight in the top three, and all nine in the top five. Its average winner percentile is 0.997, meaning the winner is placed above roughly 99.7% of eligible players on average.")
fig(doc,'v3_award_mrr.png','Figure 6. Held-out MRR by award. The learned models are compared with a validation-selected simple statistic and random expectation.',6.2)

h(doc,'5.3 Aggregate comparison and uncertainty',2)
a=agg.set_index('model')
rows=[]
for model in ['Random expectation','Selected heuristic','Logistic regression','Neural network']:
    r=a.loc[model]; rows.append([model,f'{r.top1:.3f}',f'{r.top3:.3f}',f'{r.top5:.3f}',f'{r.mrr:.3f}',f'[{r.mrr_lo:.3f}, {r.mrr_hi:.3f}]',f'{r.percentile_rank:.3f}'])
add_table(doc,['Method','Top-1','Top-3','Top-5','MRR','Bootstrap 95% MRR','Percentile'],rows,font=7.8)
body(doc,f"Logistic regression has the highest aggregate MRR at {a.loc['Logistic regression','mrr']:.3f}, compared with {a.loc['Neural network','mrr']:.3f} for the neural network and {a.loc['Selected heuristic','mrr']:.3f} for the selected simple baselines. The neural network has the strongest Top-5 result: 1.000, meaning every held-out winner is placed in the top five from the full eligible pool.")
body(doc,f"The paired logistic-minus-neural MRR difference is only {log_nn[0]:.3f}, with a season-bootstrap 95% interval from {log_nn[1]:.3f} to {log_nn[2]:.3f}. Because this interval crosses zero by a wide margin, we do not claim that logistic regression is generally better. The same is true when either learned model is compared with the selected heuristic; the current nine held-out award-seasons are not enough for a narrow statistical interval.")
fig(doc,'v3_mrr_uncertainty.png','Figure 7. Aggregate MRR and season-bootstrap uncertainty across the nine held-out award-season groups.',5.8)

h(doc,'6. Award-Specific Analysis',1)
h(doc,'6.1 MVP',2)
body(doc,"MVP is the clearest example of why the full-league experiment is useful. In 2017-18, all three selected approaches correctly rank James Harden first out of 335 eligible players. In 2018-19, Giannis Antetokounmpo is ranked second by BPM, logistic regression, and the neural network; James Harden is first for all three. In 2019-20, BPM correctly ranks Giannis first, the neural ensemble ranks him second, and logistic regression ranks him sixth.")
body(doc,"The 2018-19 error is understandable from the inputs. Harden averaged 36.1 points and had 15.2 Win Shares, while Giannis had 27.7 points and 14.4 Win Shares. Unlike the first version of the project, team win percentage is now included, so Milwaukee's stronger record is represented. Even with that feature, Harden's individual production remains strong enough to lead the learned models. This shows that adding the missing team variable helps the representation but does not turn a subjective vote into a deterministic formula.")

h(doc,'6.2 DPOY',2)
body(doc,"DPOY is the least stable task. Logistic regression ranks Rudy Gobert first in 2017-18 and 2018-19, but ranks 2019-20 winner Giannis 53rd. The neural ensemble ranks the winners third, first, and fifth in those same seasons. Even the simple DBPM heuristic ranks the winners eighth, ninth, and first.")
body(doc,"The new feature set is better than the first report because it includes Defensive Win Shares and DBPM, but DPOY still depends on information that is difficult to summarize in season-level statistics. Shot deterrence, matchup difficulty, switching, help defense, and team scheme are not fully captured. The seed-stability experiment also shows that the DPOY network is more sensitive to initialization than MVP or ROTY. We interpret that as a warning that the available defensive signal is weaker and more variable.")

h(doc,'6.3 ROTY',2)
body(doc,"ROTY is the most consistent learned-model result. Logistic regression and the neural network rank Ben Simmons first in 2017-18, Luka Doncic first in 2018-19, and Ja Morant first in 2019-20. This is a stronger result than the original report because the models are now choosing among 53-62 rookies rather than five eventual finalists.")
body(doc,"The validation-selected simple baseline for ROTY is minutes per game. It ranks the winner first only once in the three final seasons, while both learned models are correct in all three. This suggests that combining production, efficiency, role, and advanced statistics adds useful information beyond playing time alone.")

h(doc,'6.4 Held-out rank details',2)
body(doc,"The table below shows the winner rank for every final award-season. This is useful because aggregate MRR can hide very different types of errors. A rank of 2 means the model nearly chose the winner; a rank of 53 is a much larger miss even though both count as Top-1 errors.")
pred=pd.read_csv(R/'v3_test_predictions.csv')
hr=rankings[rankings.model.str.startswith('Heuristic ')].copy()
rank_rows=[]
for award_name in ['MVP','DPOY','ROTY']:
    for sy in [2018,2019,2020]:
        winner=pred[(pred.award==award_name)&(pred.season_end==sy)&(pred.winner==1)].player.iloc[0]
        lg=int(rankings[(rankings.award==award_name)&(rankings.season_end==sy)&(rankings.model=='Logistic regression')].winner_rank.iloc[0])
        nn=int(rankings[(rankings.award==award_name)&(rankings.season_end==sy)&(rankings.model=='Neural network')].winner_rank.iloc[0])
        hh=hr[(hr.award==award_name)&(hr.season_end==sy)].iloc[0]
        pool=int(hh.candidate_count)
        rank_rows.append([award_name,f'{sy-1}-{str(sy)[-2:]}',winner,lg,nn,int(hh.winner_rank),pool])
add_table(doc,['Award','Season','Winner','Logistic rank','NN rank','Heuristic rank','Pool'],rank_rows,font=7.5)

h(doc,'6.5 Two useful failure cases',2)
body(doc,"The 2018-19 MVP race is a near-miss rather than a complete model failure. Giannis is second for both learned models, while James Harden is first. The model sees Harden's extreme scoring and strong advanced metrics, while Giannis has the stronger team win percentage and defensive profile. The disagreement is therefore between two realistic candidates rather than an arbitrary player from the league.")
g=pred[(pred.award=='MVP')&(pred.season_end==2019)].copy()
rows=[]
for model,col in [('Logistic','logistic_score'),('Neural network','nn_probability')]:
    for _,r in g.sort_values(col,ascending=False).head(3).iterrows():
        rows.append([model,r.player,r.team,f'{r.PTS:.1f}',f'{r.WS:.1f}',f'{r.BPM:.1f}',f'{r.team_win_pct:.3f}',int(r.winner)])
add_table(doc,['Model','Player','Team','PTS','WS','BPM','Team win %','Winner'],rows,font=7.5)
body(doc,"The 2019-20 DPOY race is a different kind of error. Logistic regression ranks Giannis 53rd even though the neural network still keeps him fifth. Rudy Gobert is ranked first by both learned models. This case is one reason we do not rely on a single model family for the conclusion. It also shows that even with DWS and DBPM, season-level statistics do not fully reproduce DPOY voting.")
g=pred[(pred.award=='DPOY')&(pred.season_end==2020)].copy()
rows=[]
for model,col in [('Logistic','logistic_score'),('Neural network','nn_probability')]:
    for _,r in g.sort_values(col,ascending=False).head(5).iterrows():
        rows.append([model,r.player,r.team,f'{r.DWS:.1f}',f'{r.DBPM:.1f}',f'{r.team_win_pct:.3f}',int(r.winner)])
add_table(doc,['Model','Player','Team','DWS','DBPM','Team win %','Winner'],rows,font=7.4)

h(doc,'6.6 Neural seed-stability check',2)
seed_summary=seedstab.groupby('award').mrr.agg(['mean','std','min','max']).reset_index()
rows=[[r.award,f'{r["mean"]:.3f}',f'{r["std"]:.3f}',f'{r["min"]:.3f}',f'{r["max"]:.3f}'] for _,r in seed_summary.iterrows()]
add_table(doc,['Award','Mean rolling MRR','Std. dev.','Minimum','Maximum'],rows,font=8.0)
body(doc,"This check supports two different conclusions. MVP is not sensitive to initialization in the selected setup, and ROTY is fairly stable. DPOY is much less stable, which matches the larger model disagreement seen in the final test. The five-seed final ensemble is used partly to reduce this initialization noise.")

doc.add_page_break()
h(doc,'7. Feature Interpretation',1)
body(doc,"Because the logistic inputs are standardized, coefficient direction is easy to compare within each award. We still avoid causal interpretation because many basketball variables are strongly correlated. A coefficient can change when another correlated variable enters the model, especially with a rare positive label.")
for i,a_name in enumerate(['MVP','DPOY','ROTY'],start=8):
    g=coef[coef.award==a_name]
    pos=g.nlargest(5,'coefficient'); vals=', '.join(f"{r.feature} ({r.coefficient:.2f})" for _,r in pos.iterrows())
    if a_name=='MVP':
        body(doc,f"For MVP, the largest positive coefficients are {vals}. Team win percentage is the largest positive coefficient, which is a useful change from the earlier player-only version. The model now has a direct way to represent team success.")
    elif a_name=='DPOY':
        body(doc,f"For DPOY, the largest positive coefficients are {vals}. Defensive Win Shares, minutes, team win percentage, and steals all appear near the positive end. Some shooting variables also receive large coefficients, which is a reminder that correlated features and a rare winner label can make individual coefficient values unstable.")
    else:
        body(doc,f"For ROTY, the largest positive coefficients are {vals}. Points, starts, offensive Win Shares, assists, and VORP match the idea that rookie voting rewards immediate production and a meaningful role.")
    fig(doc,f'v3_feature_coefficients_{a_name}.png',f'Figure {i}. Standardized logistic-regression coefficients for {a_name}.',5.5)

h(doc,'8. Discussion',1)
body(doc,"Moving from five known finalists to the full eligible pool changes the meaning of the project. Random ranking now has aggregate MRR near 0.040. The learned models are around 0.73-0.74 and place almost every winner near the very top of hundreds of eligible players. That is a much more realistic result than the earlier finalist-only experiment.")
body(doc,"The new data also change how we compare model complexity. Logistic regression has slightly higher aggregate MRR, while the neural network has better Top-3 and Top-5 coverage. There is no statistically clear winner between the two with only nine final award-season groups. That is consistent with the course idea that a more flexible model is not automatically better when the amount of independent historical data is limited.")
body(doc,"The simple baselines are still important. BPM is extremely strong for MVP validation and does well on the final test. DBPM is useful for DPOY but inconsistent. Minutes per game is a useful ROTY baseline but is clearly weaker than the learned models in the final three seasons. These comparisons make the machine-learning result easier to judge because we are not comparing only one complex model against another complex model.")
body(doc,"The main engineering lesson is that data representation and evaluation design matter at least as much as model size. We improved the project most by expanding from 10 to 20 seasons, removing the top-five selection bias, adding team and defensive features, and using chronological validation. None of those changes required a more exotic architecture.")

h(doc,'9. Limitations and Future Work',1)
for text in [
"The historical source ends in 2020. Twenty seasons are much better than ten, but the model still has only 20 independent seasons per award.",
"The games-played eligibility threshold is a practical project rule rather than the exact official eligibility process used by voters. A future version could use an official award-eligibility rule if one can be defined consistently across eras.",
"Team win percentage is missing for about 5% of rows because of historical franchise-code mismatches in the public source. We handle this without leakage using training-fold median imputation, but a cleaner team-season join would be preferable.",
"The final untouched test contains three seasons per award. Rolling validation gives additional historical evidence, but confidence intervals across nine final award-season cases are still wide.",
"DPOY remains difficult to represent. Tracking data, opponent field-goal effects, matchup data, and team defensive context could improve the defensive feature set, but those measures are not consistently available for the full 2001-2020 period.",
"Award voting is partly subjective. Narrative, reputation, team expectations, and voter preferences may remain unobserved even with a much richer statistical dataset."
]: bullet(doc,text)
body(doc,"If we continued the project, the first improvement would be a clean team-season table that removes the remaining win-percentage gaps and adds team offensive/defensive rating. The second would be a modern-era DPOY experiment with richer defensive tracking. We would make those data improvements before trying a more complicated network.")

h(doc,'10. Reproducibility',1)
body(doc,"The repository separates data acquisition, model training, figure generation, and report generation so every reported result can be traced to code and saved output files. The model-ready CSV contains the full 2001-2020 award pools used in this report.")
rows=[
['src/acquire_data.py','Builds the 2001-2020 pre-vote award pools and labels winners.'],
['src/train_models.py','Runs heuristic selection, rolling logistic/NN model selection, fair final refits, and held-out evaluation.'],
['src/check_seed_stability.py','Repeats the selected neural setup across additional seeds on rolling folds.'],
['src/make_figures.py','Creates the workflow, split, performance, uncertainty, and audit figures.'],
['src/generate_report.py','Builds this editable report from the saved results.']]
add_table(doc,['File','Purpose'],rows,font=8.1)
body(doc,"The key leakage checks are built into the pipeline. Outcome variables are removed before training. Imputation and scaling are refit inside each chronological fold. Heuristic choice, logistic C, neural architecture, regularization, and epoch count are selected without using 2018-2020. The final test is evaluated only after these choices are fixed.")

h(doc,'11. Conclusions',1)
body(doc,"This project built a full-league historical ranking pipeline for NBA MVP, DPOY, and ROTY. The final dataset covers 20 seasons and removes the biggest weakness of the first version: the model no longer receives the eventual top five vote-getters as its candidate set. Instead, it ranks the winner among hundreds of eligible players for MVP and DPOY and dozens of first-year players for ROTY.")
body(doc,"On the nine untouched 2018-2020 award-season tests, logistic regression ranks six winners first and reaches aggregate MRR = 0.743. The neural ensemble ranks five winners first, eight in the top three, and all nine in the top five, with MRR = 0.726. Both are far above random ranking, while a validation-selected simple heuristic reaches MRR = 0.637. The paired uncertainty analysis does not show a clear overall winner between logistic regression and the neural network.")
body(doc,"The most useful result is not that one model wins by a few hundredths of MRR. The project shows how classification, neural networks, backpropagation, regularization, and generalization behave in a real prediction problem. It also shows that improving the candidate definition, historical sample, team context, and validation design had a larger effect on the quality of the study than simply adding more layers.")

h(doc,'References',1)
refs=[
'[1] C. M. Bishop and H. Bishop, Deep Learning: Foundations and Concepts. Springer, 2024. https://www.bishopbook.com/',
'[2] Basketball-Reference, NBA Most Valuable Player award history and player statistics. https://www.basketball-reference.com/awards/mvp.html',
'[3] N. Vellanki, NBA_Stats_and_MVP_Predictor, public GitHub repository documenting the Kaggle historical NBA player-statistics and MVP-share dataset. https://github.com/nvellanki11/NBA_Stats_and_MVP_Predictor',
'[4] NBA.com, NBA Defensive Player of the Year Award Winners. https://www.nba.com/news/history-defensive-player-of-the-year-winners',
'[5] NBA.com, NBA Rookie of the Year Award Winners. https://www.nba.com/news/history-rookie-of-the-year-winners',
'[6] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.',
'[7] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," Advances in Neural Information Processing Systems 32, 2019.',
'[8] H. He and E. A. Garcia, "Learning from Imbalanced Data," IEEE Transactions on Knowledge and Data Engineering, vol. 21, no. 9, pp. 1263-1284, 2009.',
'[9] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," PLOS ONE, vol. 10, no. 3, e0118432, 2015.'
]
for ref in refs: body(doc,ref)

h(doc,'Appendix A. Dataset and Test-Set Audit',1)
summary=[]
for a_name in ['MVP','DPOY','ROTY']:
    g=data[data.award==a_name]; counts=g.groupby('season_end').size()
    summary.append([a_name,f'{len(g):,}',g.season_end.nunique(),int(counts.min()),int(counts.max()),f'{g.team_win_pct.isna().mean()*100:.1f}%'])
add_table(doc,['Award','Rows','Seasons','Min pool','Max pool','Missing team win %'],summary,font=8.2)
body(doc,"The final held-out winner ranks are listed below. These are the ranks used to calculate Top-K and MRR; lower is better.")
rows=[]
for _,r in rankings[rankings.model.isin(['Logistic regression','Neural network'])].sort_values(['award','season_end','model']).iterrows():
    rows.append([r.award,r.season,r.model,int(r.winner_rank),int(r.candidate_count),f'{r.percentile_rank:.3f}'])
add_table(doc,['Award','Season','Model','Winner rank','Pool size','Percentile'],rows,font=7.8)

h(doc,'Appendix B. Repository',1)
body(doc,'GitHub repository: https://github.com/JaewonCho1/NBA-Award-Predictions')
body(doc,'Primary model-ready dataset: data/nba_award_full_league_2001_2020.csv')
body(doc,'Primary training script: src/train_models.py')
body(doc,'All reported result tables are saved under results/ and all figures are generated under figures/.')

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print(OUT)
