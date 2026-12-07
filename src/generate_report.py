from pathlib import Path
import json
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'; F=ROOT/'figures'; OUT=ROOT/'report'/'MAE551_NBA_Award_Predictions_Final_Report.docx'
metrics=pd.read_csv(R/'test_metrics.csv')
rankings=pd.read_csv(R/'test_rankings.csv')
coef=pd.read_csv(R/'logistic_coefficients.csv')
ngrid=pd.read_csv(R/'nn_validation_grid.csv')
with open(R/'selected_nn_configs.json') as f: configs=json.load(f)

def add_bottom_border(cell, color='D9D9D9', sz='6'):
    tcPr=cell._tc.get_or_add_tcPr(); borders=tcPr.first_child_found_in('w:tcBorders')
    if borders is None:
        borders=OxmlElement('w:tcBorders'); tcPr.append(borders)
    b=OxmlElement('w:bottom'); b.set(qn('w:val'),'single'); b.set(qn('w:sz'),sz); b.set(qn('w:space'),'0'); b.set(qn('w:color'),color); borders.append(b)

def set_cell_shading(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)

def add_page_number(paragraph):
    paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=paragraph.add_run()
    fldChar1=OxmlElement('w:fldChar'); fldChar1.set(qn('w:fldCharType'),'begin')
    instrText=OxmlElement('w:instrText'); instrText.set(qn('xml:space'),'preserve'); instrText.text=' PAGE '
    fldChar2=OxmlElement('w:fldChar'); fldChar2.set(qn('w:fldCharType'),'end')
    run._r.append(fldChar1); run._r.append(instrText); run._r.append(fldChar2)

def add_table(doc, headers, rows, widths=None, font_size=8.5):
    t=doc.add_table(rows=1, cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style='Table Grid'
    for i,h in enumerate(headers):
        c=t.rows[0].cells[i]; c.text=str(h); set_cell_shading(c,'EDEDED'); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for run in c.paragraphs[0].runs: run.bold=True; run.font.size=Pt(font_size)
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row):
            cells[i].text=str(v)
            for p in cells[i].paragraphs:
                for run in p.runs: run.font.size=Pt(font_size)
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    doc.add_paragraph()
    return t

def add_fig(doc, filename, caption, width=5.9):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(F/filename), width=Inches(width))
    cp=doc.add_paragraph(); cp.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=cp.add_run(caption); r.italic=True; r.font.size=Pt(9)
    return cp

def add_eq(doc,text):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run(text); r.font.name='Cambria Math'; r.font.size=Pt(11)

def body(doc,text):
    p=doc.add_paragraph(); p.style='Body Text'; p.add_run(text); return p

def bullet(doc,text):
    p=doc.add_paragraph(style='List Bullet'); p.add_run(text); return p

def heading(doc,text,level=1):
    return doc.add_heading(text,level=level)

# Document setup
doc=Document(); sec=doc.sections[0]
sec.top_margin=Inches(.78); sec.bottom_margin=Inches(.72); sec.left_margin=Inches(.88); sec.right_margin=Inches(.88)
styles=doc.styles
styles['Normal'].font.name='Times New Roman'; styles['Normal'].font.size=Pt(10.5)
styles['Body Text'].font.name='Times New Roman'; styles['Body Text'].font.size=Pt(10.5); styles['Body Text'].paragraph_format.space_after=Pt(6); styles['Body Text'].paragraph_format.line_spacing=1.05
for s in ['Title','Heading 1','Heading 2','Heading 3']:
    styles[s].font.name='Times New Roman'
styles['Title'].font.size=Pt(20); styles['Title'].font.bold=True
styles['Heading 1'].font.size=Pt(14); styles['Heading 1'].font.bold=True
styles['Heading 2'].font.size=Pt(12); styles['Heading 2'].font.bold=True
styles['Heading 3'].font.size=Pt(11); styles['Heading 3'].font.bold=True
styles['Heading 1'].paragraph_format.space_before=Pt(10); styles['Heading 1'].paragraph_format.space_after=Pt(4)
styles['Heading 2'].paragraph_format.space_before=Pt(7); styles['Heading 2'].paragraph_format.space_after=Pt(3)
# page numbers
for s in doc.sections: add_page_number(s.footer.paragraphs[0])

# Title page
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.space_after=Pt(20)
r=p.add_run('Machine Learning and NBA Award Predictions'); r.bold=True; r.font.size=Pt(22); r.font.name='Times New Roman'
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run('MAE 551/451 - Applied Machine Learning for Mechanical and Aerospace Engineers'); r.font.size=Pt(12)
for txt in ['Jaewon Choi and Kiedis Connell','Arizona State University','Fall 2026','Instructor: Dr. Houlong Zhuang']:
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run(txt).font.size=Pt(11)
doc.add_paragraph('\n')
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run('Final Project Report'); r.bold=True; r.font.size=Pt(14)
doc.add_page_break()

heading(doc,'Abstract',1)
body(doc,"NBA award voting is an appealing test case for applied machine learning because the inputs are measurable but the target is partly subjective. This project asks whether regular-season player statistics can rank the eventual winner of the NBA Most Valuable Player (MVP), Defensive Player of the Year (DPOY), and Rookie of the Year (ROTY) awards above other serious candidates. A compact dataset was constructed from Basketball-Reference award tables for ten seasons from 2010-11 through 2019-20. For each award and season, the top five vote-getters were retained, giving 150 candidate-season observations. The models used 13 player-performance features while explicitly excluding award rank, vote totals, vote share, player identity, and team identity from the inputs. The first six seasons were used for training, the next two for validation, and the final two seasons for a genuinely held-out test.")
body(doc,"Two model families were compared. The baseline was class-weighted logistic regression. The deep-learning model was a feedforward neural network implemented in PyTorch. Rather than treating the five finalists as independent binary examples, the network produced one score per candidate and a season-level softmax distribution, with cross-entropy loss on the actual winner. Capacity, dropout, and L2 weight decay were selected using only validation seasons. Evaluation emphasized ranking metrics because one winner is chosen per award-season. Across the six held-out award-season cases, both model families ranked two winners first. Logistic regression had a slightly higher aggregate mean reciprocal rank (0.597 versus 0.575) and better average Top-3 performance, while the neural network achieved the higher average precision-recall AUC. The clearest result was ROTY: both methods ranked Luka Doncic first in 2018-19 and Ja Morant first in 2019-20, and the neural network achieved perfect held-out ROTY ranking. MVP and DPOY were substantially harder. These failures are informative: player-only box-score and Win Shares features do not fully represent team success, defensive impact, availability context, and voting preferences. The study therefore demonstrates both the usefulness and the limitations of supervised learning for a human-voted sports outcome, while directly applying course concepts in classification, neural networks, gradient-based optimization, backpropagation, regularization, and generalization.")

heading(doc,'1. Introduction',1)
body(doc,"Each NBA season ends with a set of individual awards that summarize how players were judged by media voters. The outcome is not random, but it is also not determined by a single formula. A Most Valuable Player candidate may combine scoring, efficiency, playmaking, durability, and team success. A Defensive Player of the Year candidate may create value through rim protection, switching, positioning, communication, and team defensive structure, only part of which appears in traditional box scores. Rookie of the Year voting usually compares a much smaller group of first-year players and often tracks playing time and offensive production more directly. These differences make the three awards a useful controlled comparison for machine learning.")
body(doc,"The project began from the proposal that feedforward neural networks could be trained on historical statistics and compared with a simpler logistic-regression baseline. That proposal maps directly to the supervised-learning material emphasized in Bishop and Bishop: single-layer classification, deep neural networks, gradient descent, backpropagation, and regularization [1]. The objective was not to force a large or fashionable architecture onto a small tabular dataset. Instead, the goal was to test whether additional nonlinear capacity actually improves generalization to future seasons, and to explain failures when it does not.")
body(doc,"The central research question is: given the regular-season statistics of a small set of leading award candidates, can a model rank the eventual winner first in an unseen season? Three secondary questions follow. First, is logistic regression competitive with a neural network when the number of training seasons is small? Second, does increasing network capacity or regularization improve held-out ranking? Third, do the features that matter differ in intuitive ways between MVP, DPOY, and ROTY?")
body(doc,"A major design decision was to formulate the final experiment as retrospective ranking among the top five actual vote-getters, not as league-wide candidate discovery. A league-wide binary classifier would contain one positive player and hundreds of negatives each season; raw accuracy would then be nearly meaningless. Restricting to five serious candidates makes ranking interpretable and creates a consistent one-of-five decision. The tradeoff is candidate-selection bias: the experiment does not answer whether a model can identify the five finalists before voting. This limitation is treated explicitly throughout the report.")
add_fig(doc,'workflow.png','Figure 1. End-to-end experimental workflow. Award-voting information is used only to construct labels and evaluate rankings, never as an input feature.',6.2)

heading(doc,'2. Course Concepts and Technical Background',1)
heading(doc,'2.1 Logistic classification baseline',2)
body(doc,"The baseline follows the single-layer classification framework developed in Chapter 5 of Bishop and Bishop [1]. For a standardized feature vector x, logistic regression first forms a linear score z = w^T x + b and then maps that score to a probability with the sigmoid function. The model is intentionally limited: the log-odds are linear in the input features. That limitation is useful because it creates an interpretable benchmark. If the neural network cannot improve on this model, extra nonlinear capacity is not justified by the data.")
add_eq(doc,'p(y = 1 | x) = sigmoid(w^T x + b) = 1 / (1 + exp(-(w^T x + b)))')
body(doc,"The implementation used scikit-learn [4] with balanced class weights. The regularization strength C was selected on validation seasons. After C was selected, the baseline was refit on the combined training and validation seasons and evaluated once on the held-out test seasons. Because the final prediction task is ranking, the logistic probability is used primarily as a monotonic score for ordering candidates.")

heading(doc,'2.2 Feedforward neural network',2)
body(doc,"The neural model implements the feedforward computation described in Chapters 6-8 of the course text [1]. Each hidden layer applies an affine transformation followed by a rectified linear unit (ReLU). For layer l, the activation can be written as h_l = ReLU(W_l h_(l-1) + b_l). The final layer outputs one scalar score for each candidate. Backpropagation computes derivatives of the loss with respect to every weight and bias, and Adam uses those gradients to update the parameters. Although Adam is an adaptive optimizer rather than plain gradient descent, the optimization principle is the same: parameters move in directions informed by the gradient of an objective.")
add_eq(doc,'h_1 = ReLU(W_1 x + b_1),     h_2 = ReLU(W_2 h_1 + b_2),     s = W_o h_L + b_o')
body(doc,"Because each season has exactly one award winner among five retained candidates, the final network uses a groupwise softmax rather than five unrelated sigmoid outputs. If s_i is the network score for candidate i in a season, the normalized probability for that candidate is p_i = exp(s_i) / sum_j exp(s_j). The season-level loss is the negative log-probability assigned to the true winner. This is ordinary cross-entropy applied to a one-of-five choice and is closer to the real ranking task than independent binary predictions.")
add_eq(doc,'p_i = exp(s_i) / sum_j exp(s_j),              L_season = -log(p_winner)')

heading(doc,'2.3 Generalization, regularization, and model capacity',2)
body(doc,"Chapter 9 emphasizes that strong training performance is not the same as strong generalization [1]. That distinction is central here because the number of independent seasons is small. Three capacities were tested: a small network with one 16-unit hidden layer, a medium network with 32 and 16 hidden units, and a large network with 64, 32, and 16 hidden units. Dropout rates of 0 and 0.3 and L2 weight decay values of 0 and 10^-3 were crossed with those capacities. Hyperparameters were never chosen by looking at the test seasons.")
add_eq(doc,'L_regularized = L_data + lambda * ||w||_2^2')
body(doc,"The experiment therefore treats model capacity as an empirical question. A larger network can represent more complex functions, but on a small tabular dataset that flexibility may increase variance rather than discover useful nonlinear structure. Dropout injects stochastic masking during training, while L2 weight decay discourages unnecessarily large weights. Early stopping on validation cross-entropy provides an additional regularization mechanism.")

heading(doc,'2.4 Imbalance and ranking metrics',2)
body(doc,"Award prediction is naturally imbalanced. A league-wide season would have one winner and several hundred non-winners. Research on imbalanced learning warns that accuracy can be misleading under such class skew [6], and precision-recall analysis is often more informative than ROC analysis when positives are rare [7]. The top-five candidate restriction reduces the candidate-level ratio to one winner and four non-winners, but the final decision is still intrinsically one-of-five. For that reason, the primary metrics are Top-1 accuracy, Top-3 accuracy, and mean reciprocal rank (MRR). ROC-AUC and precision-recall AUC are retained as supporting candidate-level measures.")
add_eq(doc,'MRR = (1 / S) * sum_s (1 / r_s),    where r_s is the predicted rank of the true winner in season s')

heading(doc,'3. Dataset and Preprocessing',1)
heading(doc,'3.1 Data source and construction',2)
body(doc,"Basketball-Reference award pages were used as the primary data source [2]. Those pages combine voting results with a compact set of season statistics for each vote-getter. Ten seasons were extracted, from 2010-11 through 2019-20, for MVP, DPOY, and ROTY. For each award-season pair, the first five rows of the voting table were retained. The final dataset therefore contains 10 seasons x 3 awards x 5 candidates = 150 observations and 30 positive winner labels.")
body(doc,"A public NBA machine-learning repository by gmalim was used as a reproducibility and source-structure reference [3]. It documents Basketball-Reference data families for regular player statistics, advanced statistics, team statistics, rookie statistics, and award voting from 2000-2020. The present project does not copy that repository's modeling results. Instead, it uses a compact independently constructed extract so that every row and leakage-sensitive column can be audited directly.")
add_fig(doc,'class_distribution.png','Figure 2. Candidate-level class distribution. Each award contains 50 candidate rows and 10 winners.',5.6)

heading(doc,'3.2 Features and leakage control',2)
body(doc,"The final feature vector contains 13 numerical variables. They include workload (games and minutes), box-score production, shooting percentages, and two Win Shares measures. Critically, award voting fields are not used as predictors. Rank, first-place votes, points won, maximum voting points, and vote share all contain direct information about the target and would create severe leakage. Player name and team abbreviation are also excluded, preventing the model from memorizing identities or team labels.")
feat_rows=[
('age','Player age','Yes'),('G','Games played','Yes'),('MP','Minutes per game','Yes'),('PTS','Points per game','Yes'),('TRB','Total rebounds per game','Yes'),('AST','Assists per game','Yes'),('STL','Steals per game','Yes'),('BLK','Blocks per game','Yes'),('FG%','Field-goal percentage','Yes'),('3P%','Three-point percentage','Yes'),('FT%','Free-throw percentage','Yes'),('WS','Win Shares','Yes'),('WS/48','Win Shares per 48 minutes','Yes'),('vote_share / points / rank','Award voting outcome','No - leakage'),('player / team','Identifiers','No')]
add_table(doc,['Variable','Description','Model input?'],feat_rows,widths=[1.2,3.5,1.2],font_size=8.5)
body(doc,"Eight missing three-point percentages occur for candidates who either did not attempt a meaningful three-point sample or had a blank value in the source table. Missing 3P% values are median-imputed using only the training data. All model features are then standardized as x' = (x - mu_train) / sigma_train. The imputer and scaler are fit on training seasons and applied unchanged to validation and test seasons, preventing future-season information from entering preprocessing.")
add_eq(doc,"x' = (x - mean_train) / standard_deviation_train")
add_fig(doc,'feature_correlations.png','Figure 3. Correlations among the numerical player features, winner label, and vote share. Voting share is shown for analysis only and is not a model input.',5.8)

heading(doc,'3.3 Chronological split',2)
body(doc,"Randomly splitting players would allow candidates from the same historical season to appear in both training and testing, which would be unrealistic for the intended use. The data are therefore divided by time. Seasons ending in 2011-2016 form the training set, 2017-2018 form the validation set, and 2019-2020 form the test set. The same split is applied separately to all three awards. This creates six independent training seasons, two validation seasons, and two held-out test seasons per award.")
add_fig(doc,'season_split.png','Figure 4. Chronological split. The test seasons are never used for preprocessing, hyperparameter selection, or early stopping.',6.0)
body(doc,"The 2011-12 lockout season and the shortened 2019-20 season create natural schedule-length variation. Games played and Win Shares therefore have different season-length contexts. The model is allowed to learn from games played as an availability signal, but this schedule variation is another reason to interpret individual coefficients cautiously.")

heading(doc,'3.4 Scope change from the original abstract',2)
body(doc,"The original abstract proposed using both player statistics and team performance. The final reproducible extract uses the player-level features that appear consistently beside award voting in the source tables. A team win-percentage variable was not added after the fact from an inconsistently matched secondary table. This is a deliberate transparency choice, not an assumption that team success is irrelevant. In fact, the MVP failure analysis strongly suggests the opposite. The public source structure confirms that separate team-performance tables exist [3], and joining a verified team-season record is the highest-priority extension of the work.")

heading(doc,'4. Experimental Methodology',1)
heading(doc,'4.1 Logistic-regression baseline',2)
body(doc,"A separate logistic-regression model is fit for each award. Candidate rows are labeled 1 for the winner and 0 otherwise. Balanced class weights counter the remaining four-to-one candidate imbalance. The inverse regularization strength C is selected from {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30} using validation ranking and precision-recall performance. The selected C values are 0.1 for MVP, 0.01 for DPOY, and 0.03 for ROTY. The especially strong DPOY regularization is an early signal that the available defensive features provide weak and unstable separation.")

heading(doc,'4.2 Neural-network capacity and regularization experiment',2)
body(doc,"For every award, 12 neural configurations were evaluated: three capacities x two dropout settings x two weight-decay settings. Each configuration was trained with three fixed random seeds (7, 42, and 101) so that a single lucky initialization did not determine model selection. Adam used a learning rate of 0.02. Early stopping monitored validation season-level cross-entropy with patience of 35 epochs. Configuration selection prioritized validation MRR, followed by Top-1 accuracy, precision-recall AUC, and cross-entropy as tie-breakers.")
config_rows=[]
for a in ['MVP','DPOY','ROTY']:
    c=configs[a]; config_rows.append([a,c['capacity'],c['hidden'],f"{c['dropout']:.1f}",f"{c['weight_decay']:.3g}",f"{c['val_mrr']:.3f}",c['median_best_epoch']])
add_table(doc,['Award','Capacity','Hidden units','Dropout','Weight decay','Val. MRR','Median best epoch'],config_rows,font_size=8.0)
body(doc,"All three awards selected the small 16-unit architecture. MVP and DPOY selected weight decay of 10^-3, while ROTY selected no weight decay. All three selected 0.3 dropout. The marginal averages across the entire grid should not be overinterpreted: small networks produced the highest mean validation MRR (0.571), while medium and large networks were approximately 0.496 and 0.494. Dropout and weight decay did not improve every configuration on average, but they were useful within the selected small-network combinations. This interaction is consistent with regularization being data- and capacity-dependent rather than universally beneficial.")
add_fig(doc,'capacity_dropout_validation.png','Figure 5. Validation MRR across capacity and dropout settings, averaged across awards and weight-decay choices. Small networks generalize best in this small-data regime.',5.9)
add_fig(doc,'weight_decay_validation.png','Figure 6. Marginal validation effect of L2 weight decay. The overall effect is modest, emphasizing that capacity reduction was more important than stronger regularization.',5.4)

heading(doc,'4.3 Evaluation protocol',2)
body(doc,"For each held-out season, candidate probabilities are converted to a ranking. Top-1 is 1 only when the actual award winner has the highest predicted score. Top-3 asks whether the winner is at least among the three highest-scoring candidates. MRR rewards correct or near-correct placement continuously. Supporting metrics include ROC-AUC, precision-recall AUC, and the Spearman correlation between model score and actual vote share. Vote share is used only after prediction for analysis.")
body(doc,"The use of only two test seasons per award means Top-1 values can change only in increments of 0.5. For that reason, the report treats metrics as descriptive evidence rather than precise population estimates. Award-specific error analysis is at least as important as a single aggregate score.")

heading(doc,'5. Results',1)
heading(doc,'5.1 Held-out quantitative results',2)
rows=[]
for _,r in metrics.sort_values(['award','model']).iterrows():
    rows.append([r['award'],'Logistic' if r['model'].startswith('Logistic') else 'Neural network',f"{r.top1:.3f}",f"{r.top3:.3f}",f"{r.mrr:.3f}",f"{r.roc_auc:.3f}",f"{r.pr_auc:.3f}",f"{r.spearman:.3f}"])
add_table(doc,['Award','Model','Top-1','Top-3','MRR','ROC-AUC','PR-AUC','Vote-share rho'],rows,font_size=7.8)
body(doc,"The strongest result is the consistency of ROTY prediction. Both models rank the correct winner first in both test seasons, producing Top-1 = 1.0 and MRR = 1.0. The neural network also reaches ROC-AUC = 1.0 and PR-AUC = 1.0 on the ten held-out ROTY candidate rows. MVP is more difficult: neither model ranks Giannis Antetokounmpo first in 2018-19 or 2019-20, although logistic regression places him second in both seasons and therefore attains MRR = 0.500. DPOY is the hardest task. The logistic model ranks the winners fourth and third in the two test seasons (MRR = 0.292), while the neural network ranks them fifth and second (MRR = 0.350).")
body(doc,"Averaged across the three awards, both model families identify 2 of the 6 held-out winners as the top candidate. Logistic regression has slightly higher aggregate MRR (0.597 versus 0.575) and Top-3 accuracy (0.833 versus 0.667). The neural network has slightly higher average PR-AUC (0.509 versus 0.487). The overall message is therefore not that deep learning dominates the baseline. With only six training seasons per award, a regularized linear model remains extremely competitive.")
add_fig(doc,'test_mrr_comparison.png','Figure 7. Mean reciprocal rank on the two held-out seasons for each award.',5.7)
add_fig(doc,'test_top1_comparison.png','Figure 8. Top-1 winner accuracy on held-out seasons. Both methods correctly identify both ROTY winners and miss the MVP and DPOY winners.',5.7)

heading(doc,'5.2 MVP: individual production is not the whole voting rule',2)
body(doc,"The test-season MVP errors are revealing. In 2018-19, both models rank James Harden first even though Giannis Antetokounmpo won the award. Harden's individual statistical profile is extreme: 36.1 points per game and 15.2 Win Shares compared with Giannis at 27.7 points and 14.4 Win Shares. The available player-only feature set therefore gives the models a strong statistical reason to prefer Harden. In 2019-20 the same pattern appears again. Both models put Harden first; the logistic model ranks Giannis second, while the neural network ranks him fourth.")
mvp_top=[]
for model in ['Logistic Regression','Feedforward Neural Network']:
    g=rankings[(rankings.award=='MVP')&(rankings.model==model)&(rankings.predicted_rank<=3)].copy()
    for _,r in g.iterrows(): mvp_top.append([r.season,'Logistic' if model.startswith('Logistic') else 'Neural network',int(r.predicted_rank),r.player,int(r.actual_rank),f"{r.probability:.3f}"])
add_table(doc,['Season','Model','Pred. rank','Player','Actual vote rank','Score/prob.'],mvp_top,font_size=7.8)
body(doc,"This failure should not be read simply as a bad model. It identifies missing information in the representation. MVP voting often rewards team dominance and contextual ideas of value in addition to individual box-score production. Because team win percentage was not included in the final model, the feature vector cannot directly represent Milwaukee's regular-season success relative to Houston. The result is a concrete example of the course principle that a model can only learn from information that is represented in its inputs.")

heading(doc,'5.3 DPOY: traditional defensive statistics are especially incomplete',2)
body(doc,"DPOY shows the weakest separability. The 2018-19 winner Rudy Gobert is ranked fourth by logistic regression and fifth by the neural network. In 2019-20, winner Giannis Antetokounmpo is ranked third by logistic regression and second by the neural network. The candidate probabilities are also relatively compressed for DPOY, indicating uncertainty rather than a decisive but wrong model.")
dpoy_top=[]
for model in ['Logistic Regression','Feedforward Neural Network']:
    g=rankings[(rankings.award=='DPOY')&(rankings.model==model)&(rankings.predicted_rank<=3)].copy()
    for _,r in g.iterrows(): dpoy_top.append([r.season,'Logistic' if model.startswith('Logistic') else 'Neural network',int(r.predicted_rank),r.player,int(r.actual_rank),f"{r.probability:.3f}"])
add_table(doc,['Season','Model','Pred. rank','Player','Actual vote rank','Score/prob.'],dpoy_top,font_size=7.8)
body(doc,"Steals and blocks are only partial measurements of defense. They do not directly measure shot deterrence, off-ball positioning, switching, matchup difficulty, communication, or team defensive scheme. Win Shares per 48 minutes is an overall efficiency measure rather than a dedicated defensive impact metric. This explains why a more flexible neural network does not rescue DPOY prediction: nonlinear capacity cannot reconstruct defensive information that was never measured.")

heading(doc,'5.4 ROTY: a cleaner statistical signal',2)
body(doc,"ROTY behaves very differently. Luka Doncic is ranked first by both methods in 2018-19, and Ja Morant is ranked first by both in 2019-20. The neural network gives Doncic a season-normalized probability of 0.900 and Morant 0.958. The ordering is also reasonable below first place: Trae Young is second in the 2018-19 neural ranking, while Zion Williamson is second in the 2019-20 neural ranking despite playing only 24 games. The model therefore captures both production and availability through the feature vector.")
roty_top=[]
for model in ['Logistic Regression','Feedforward Neural Network']:
    g=rankings[(rankings.award=='ROTY')&(rankings.model==model)&(rankings.predicted_rank<=3)].copy()
    for _,r in g.iterrows(): roty_top.append([r.season,'Logistic' if model.startswith('Logistic') else 'Neural network',int(r.predicted_rank),r.player,int(r.actual_rank),f"{r.probability:.3f}"])
add_table(doc,['Season','Model','Pred. rank','Player','Actual vote rank','Score/prob.'],roty_top,font_size=7.8)
add_fig(doc,'predictions_ROTY_201819.png','Figure 9. Neural-network ROTY probabilities for 2018-19. Luka Doncic is correctly separated from the other finalists.',5.5)
add_fig(doc,'predictions_ROTY_201920.png','Figure 10. Neural-network ROTY probabilities for 2019-20. Ja Morant is correctly ranked first.',5.5)
body(doc,"The likely reason ROTY is easier is that its voting population is restricted to rookies, and first-year value is often visible in playing time and conventional production. The top candidates are therefore separated by a more direct statistical signal than DPOY. In addition, many ROTY voters are comparing players who have not yet accumulated long reputational histories, reducing one potential source of unmodeled context.")

heading(doc,'5.5 Training behavior and model capacity',2)
body(doc,"The validation sweep consistently favors small networks. This is one of the most important deep-learning results in the project. More parameters do not automatically create a better model; with limited independent seasons, extra capacity increases the space of functions the optimizer can fit without increasing the information available for generalization. The selected MVP network, for example, reaches its best validation epoch early and then begins to separate training and validation behavior.")
add_fig(doc,'training_curve_MVP.png','Figure 11. Training and validation cross-entropy for the selected MVP neural network. Early stopping prevents continued optimization from being mistaken for better generalization.',5.8)

heading(doc,'6. Feature Interpretation',1)
body(doc,"Because the input features are standardized, logistic-regression coefficients provide a useful directional comparison within each award. A positive coefficient means that, holding the other standardized features fixed, an increase in that variable raises the model's estimated winner log-odds. These coefficients should not be interpreted causally, especially when features such as points, Win Shares, and minutes are correlated.")
for award in ['MVP','DPOY','ROTY']:
    top=coef[coef.award==award].sort_values('coefficient',ascending=False).head(4)
    names=', '.join([f"{r.feature} ({r.coefficient:.3f})" for _,r in top.iterrows()])
    body(doc,f"For {award}, the largest positive standardized coefficients are {names}." + (" This matches the intuitive idea that MVP voting rewards high-value, high-volume offensive seasons." if award=='MVP' else " The DPOY coefficients are all small because the selected baseline uses strong regularization, again reflecting weak separability in the available feature space." if award=='DPOY' else " The ROTY pattern emphasizes immediate production and role size, which is consistent with how first-year players are compared."))
    add_fig(doc,f'feature_importance_{award}.png',f'Figure {12 + ["MVP","DPOY","ROTY"].index(award)}. Standardized logistic-regression coefficients for {award}.',5.4)
body(doc,"The MVP model assigns its largest positive coefficients to WS/48, Win Shares, points, and assists. That pattern is plausible: an MVP candidate is expected to combine high-value possessions with substantial offensive responsibility. The ROTY model emphasizes points, minutes, assists, and Win Shares, capturing both production and opportunity. DPOY is the most important cautionary example. Traditional defensive counting statistics do not emerge as a stable sufficient rule, and the baseline's small coefficient magnitudes are partly a consequence of the strongly regularized C = 0.01 solution.")

heading(doc,'7. Failure Analysis',1)
heading(doc,'7.1 Why MVP missed Giannis Antetokounmpo',2)
body(doc,"The repeated MVP preference for James Harden is a useful model-debugging case. In 2018-19 Harden led the candidate set in points per game and Win Shares, creating a feature profile that strongly resembles historically dominant MVP seasons. Giannis won the actual vote by a substantial margin, however, and his candidacy included dominant two-way impact and the league's best team record. The final model has no direct team-win feature and only weakly represents defense. The error is therefore a predictable consequence of the feature definition, not evidence that the optimizer failed.")
body(doc,"The same issue persists in 2019-20. A human voter can use context such as standings, team dominance, role, defensive reputation, and narrative. A stat-only model sees a narrower representation. This distinction is exactly why a research report should analyze model disagreement rather than only report a score.")

heading(doc,'7.2 Why DPOY is a measurement problem',2)
body(doc,"DPOY failure is even more structural. Blocks and steals are observable events, but many elite defensive possessions end with no box-score event at all. A rim protector can prevent an attempt; a switch defender can force a reset; a help defender can rotate correctly without recording a statistic. Team defensive rating, opponent shooting at the rim, matchup data, on/off defensive impact, and tracking statistics would provide information much closer to the award's actual meaning. Without those features, the model is asked to predict a complex defensive judgment from a narrow proxy.")

heading(doc,'7.3 Candidate-set bias and probability interpretation',2)
body(doc,"The probabilities in this report are conditional on the five retained vote-getters. They should not be read as the unconditional probability that a randomly chosen NBA player wins an award. The neural softmax explicitly sums to one only within that five-player group. Logistic probabilities are also used as ranking scores rather than calibrated league-wide winner probabilities. This distinction matters if the model is ever extended to live prediction before finalists or serious candidates are known.")

heading(doc,'8. Discussion',1)
body(doc,"The main empirical lesson is that model complexity must match data complexity and data volume. The feedforward network is capable of representing nonlinear interactions, but the experiment contains only six independent training seasons for each award. Candidate rows within the same season share a voting context and are not equivalent to 30 fully independent observations. Under these conditions, the logistic baseline is not a weak strawman; it is often the statistically sensible model.")
body(doc,"The neural-network experiment still adds value. First, it applies the forward-propagation, softmax, cross-entropy, backpropagation, gradient optimization, dropout, and weight-decay concepts from the course in a reproducible setting [1]. Second, the capacity sweep provides evidence that larger networks are not justified. Third, the network's success on ROTY shows that nonlinear scoring can work when the target is well represented by the available features. Finally, the failures demonstrate an important engineering principle: adding layers cannot compensate for missing sensors. In this project, the missing 'sensors' are team context and richer defensive measurements.")
body(doc,"The public NBA analysis repository [3] provides an instructive comparison in scope. It includes separate team-performance tables and a longer historical range. Extending the present project in that direction would likely improve the MVP representation and increase the number of independent seasons. A future version should join team win percentage, seed or conference rank, team net rating, and defensive rating before trying more sophisticated architectures. That sequence preserves scientific discipline: improve the data representation before increasing model complexity.")
body(doc,"The metrics also reinforce why ranking is the right evaluation lens. A model that places the winner second has made a much smaller error than one that places the winner fifth, even though both are 'wrong' under Top-1 accuracy. MRR captures that distinction. Vote-share correlation adds another perspective by asking whether the entire predicted ordering resembles the electorate's ordering. On average, logistic regression achieves a higher vote-share Spearman correlation than the neural network, largely because its MVP and ROTY orderings are more stable.")

heading(doc,'9. Limitations and Future Work',1)
body(doc,"The project has four major limitations. First, the dataset is small in terms of independent seasons. Ten seasons per award are enough to demonstrate the complete machine-learning workflow, but not enough for high-confidence claims about future NBA voting. Extending the history backward and forward would provide a stronger test of stability across eras.")
body(doc,"Second, the candidate set is retrospectively defined by the top five actual vote-getters. This is useful for studying winner ranking but creates candidate-selection bias. A production system would need a first-stage model that identifies plausible candidates from the full league, followed by a second-stage ranking model. That two-stage design would reintroduce severe class imbalance and would require careful use of precision-recall metrics [6,7].")
body(doc,"Third, the final feature set omits verified team-performance variables even though they were part of the original abstract. The MVP errors make this omission visible. The next data revision should add team win percentage and team-level efficiency measures through a clean team-season join. The public Basketball-Reference-derived data structure described by gmalim contains a separate team-performance family that can support that extension [3].")
body(doc,"Fourth, the defensive feature set is inadequate for DPOY. Modern defensive impact should incorporate team defensive rating, defensive on/off measures, opponent field-goal effects, rim protection, matchup information, and possibly player-tracking variables. Some of these measures are noisy themselves, so the model should not simply add every available statistic. Feature definitions should be justified by the basketball mechanism they are intended to represent.")
body(doc,"Additional future work could include uncertainty estimates across random seeds, rolling-origin evaluation over more seasons, calibrated probabilities, ordinal regression on vote share, and a Finals-prediction extension. The Finals stretch goal was intentionally not attempted here because the main award experiments already expose important data limitations; finishing the core problem thoroughly is more valuable than attaching a separate underdeveloped task.")

heading(doc,'10. Conclusions',1)
body(doc,"This project built and evaluated a complete machine-learning pipeline for NBA award prediction using real historical data. A leakage-safe candidate dataset was constructed, preprocessing was fit chronologically, logistic regression and feedforward neural networks were trained, capacity and regularization were tested, and the final models were evaluated on unseen seasons. The code, processed data, metrics, figures, and report are organized as a reproducible repository.")
body(doc,"The results support three conclusions. First, ROTY can be predicted very well from the available player statistics: both models correctly rank Luka Doncic and Ja Morant first in the held-out seasons, and the neural network achieves perfect ROTY MRR. Second, deep learning is not automatically superior on small tabular data. Logistic regression slightly outperforms the neural network in aggregate MRR and Top-3 ranking, while the validation study consistently prefers the smallest network capacity. Third, model failure is informative. MVP errors point toward missing team context, and DPOY errors show that conventional box-score statistics do not fully measure defense.")
body(doc,"The most important takeaway is therefore not a single accuracy number. The project demonstrates how the concepts from classification, neural networks, backpropagation, regularization, and generalization interact in a real prediction problem. It also shows why responsible model interpretation requires asking what information the features contain, what information they omit, and whether increased model capacity is supported by the data.")

heading(doc,'References',1)
refs=[
'[1] C. M. Bishop and H. Bishop, Deep Learning: Foundations and Concepts. Springer Cham, 2024. doi:10.1007/978-3-031-45468-4.',
'[2] Basketball-Reference, NBA award voting tables, season-ending years 2011-2020, https://www.basketball-reference.com/awards/. Accessed December 2026.',
'[3] gmalim, “NBA_analysis: Predicting the NBA All-Stars and NBA Player Awards with Machine Learning,” GitHub repository. Basketball-Reference-derived data documentation for player, team, rookie, and award-voting tables, 2000-2020.',
'[4] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.',
'[5] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” Advances in Neural Information Processing Systems 32, 2019.',
'[6] H. He and E. A. Garcia, “Learning from Imbalanced Data,” IEEE Transactions on Knowledge and Data Engineering, vol. 21, no. 9, pp. 1263-1284, 2009.',
'[7] T. Saito and M. Rehmsmeier, “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,” PLOS ONE, vol. 10, no. 3, e0118432, 2015.'
]
for x in refs:
    p=doc.add_paragraph(); p.style='Body Text'; p.paragraph_format.left_indent=Inches(.25); p.paragraph_format.first_line_indent=Inches(-.25); p.add_run(x)

heading(doc,'Appendix A. Reproducibility Checklist',1)
for x in [
'Processed dataset contains 150 candidate-season rows: 50 per award, 10 winners per award.',
'Voting outcome fields (rank, first-place votes, points won, points maximum, vote share) are excluded from all model inputs.',
'Training/validation/test seasons are separated chronologically.',
'Missing 3P% values are imputed from training medians only.',
'Feature standardization is fit on training data only for neural-network selection and on training+validation data only after logistic hyperparameters are fixed.',
'Neural capacity, dropout, and L2 weight decay are selected using validation seasons and three fixed random seeds.',
'The held-out 2018-19 and 2019-20 seasons are evaluated only after model selection.',
'All results in the report are generated by src/train_models.py and stored under results/.',
'All report figures are generated programmatically under figures/.',
'The repository includes the exact source URLs for every candidate row.'
]: bullet(doc,x)

heading(doc,'Appendix B. Repository Structure',1)
body(doc,'GitHub repository: [INSERT FINAL GITHUB REPOSITORY URL BEFORE SUBMISSION]')
repo='''nba_award_project/\n  data/\n    nba_award_candidates_2011_2020.csv\n    DATA_DICTIONARY.md\n  src/\n    build_dataset.py\n    train_models.py\n    make_diagrams.py\n    generate_report.py\n  results/\n    test_metrics.csv\n    test_rankings.csv\n    logistic_coefficients.csv\n    nn_validation_grid.csv\n    selected_nn_configs.json\n  figures/\n    [generated report figures]\n  report/\n    MAE551_NBA_Award_Predictions_Final_Report.docx\n    MAE551_NBA_Award_Predictions_Final_Report.pdf\n  README.md\n  SOURCES.md\n  requirements.txt'''
p=doc.add_paragraph(); r=p.add_run(repo); r.font.name='Courier New'; r.font.size=Pt(8.5)

# Metadata
props=doc.core_properties; props.title='Machine Learning and NBA Award Predictions'; props.subject='MAE 551/451 Final Project'; props.author='Jaewon Choi; Kiedis Connell'; props.keywords='NBA, machine learning, neural network, logistic regression, awards'
OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print(OUT)
