from pathlib import Path
import json, random, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'nba_award_candidates_2011_2020.csv'
RESULTS=ROOT/'results'; FIG=ROOT/'figures'
RESULTS.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

FEATURES=['age','G','MP','PTS','TRB','AST','STL','BLK','FG_pct','TP_pct','FT_pct','WS','WS48']
AWARDS=['MVP','DPOY','ROTY']
TRAIN_ENDS=list(range(2011,2017)) # 2010-11 through 2015-16
VAL_ENDS=[2017,2018]
TEST_ENDS=[2019,2020]
SEEDS=[7,42,101]
torch.set_num_threads(1)

random.seed(42); np.random.seed(42); torch.manual_seed(42)
df=pd.read_csv(DATA)

def fit_preprocess(train_df, other_dfs):
    imp=SimpleImputer(strategy='median')
    sc=StandardScaler()
    Xtr=imp.fit_transform(train_df[FEATURES])
    Xtr=sc.fit_transform(Xtr)
    outs=[Xtr]
    for d in other_dfs:
        outs.append(sc.transform(imp.transform(d[FEATURES])))
    return imp,sc,outs

def season_ranking_metrics(meta, probs):
    temp=meta[['season_end','season','player','winner','vote_share','rank']].copy()
    temp['prob']=np.asarray(probs)
    rows=[]
    for season_end,g in temp.groupby('season_end'):
        gs=g.sort_values('prob',ascending=False).reset_index(drop=True)
        widx=np.where(gs['winner'].values==1)[0]
        wrank=int(widx[0]+1) if len(widx) else 99
        rho=spearmanr(g['prob'],g['vote_share']).statistic
        rows.append({'season_end':int(season_end),'season':g['season'].iloc[0],
                     'top1':int(wrank==1),'top3':int(wrank<=3),'winner_rank':wrank,
                     'reciprocal_rank':1.0/wrank,'spearman_vote_share':float(rho) if np.isfinite(rho) else np.nan})
    sdf=pd.DataFrame(rows)
    return {
        'top1':float(sdf.top1.mean()),'top3':float(sdf.top3.mean()),'mrr':float(sdf.reciprocal_rank.mean()),
        'mean_winner_rank':float(sdf.winner_rank.mean()),'spearman':float(sdf.spearman_vote_share.mean())
    },sdf

def binary_metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    out={}
    try: out['roc_auc']=float(roc_auc_score(y,p))
    except: out['roc_auc']=np.nan
    try: out['pr_auc']=float(average_precision_score(y,p))
    except: out['pr_auc']=np.nan
    eps=1e-7
    try: out['log_loss']=float(log_loss(y,np.clip(p,eps,1-eps),labels=[0,1]))
    except: out['log_loss']=np.nan
    return out

def eval_probs(meta,p):
    r,_=season_ranking_metrics(meta,p)
    r.update(binary_metrics(meta['winner'],p))
    return r

class Net(nn.Module):
    def __init__(self,nin,hidden,dropout):
        super().__init__()
        layers=[]; d=nin
        for h in hidden:
            layers += [nn.Linear(d,h),nn.ReLU()]
            if dropout>0: layers += [nn.Dropout(dropout)]
            d=h
        layers += [nn.Linear(d,1)]
        self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x).squeeze(1)

def train_nn(Xtr,ytr,Xv,yv,hidden,dropout,wd,seed,max_epochs=350,patience=35,lr=0.02):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=Net(Xtr.shape[1],hidden,dropout)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
    pos=(ytr==1).sum(); neg=(ytr==0).sum(); posw=float(neg/max(pos,1))
    crit=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posw,dtype=torch.float32))
    xt=torch.tensor(Xtr,dtype=torch.float32); yt=torch.tensor(ytr,dtype=torch.float32)
    xv=torch.tensor(Xv,dtype=torch.float32); yv_t=torch.tensor(yv,dtype=torch.float32)
    best=None; bestloss=float('inf'); wait=0; history=[]
    for epoch in range(1,max_epochs+1):
        model.train(); opt.zero_grad(); logits=model(xt); loss=crit(logits,yt); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl=float(crit(model(xv),yv_t).item())
        history.append((epoch,float(loss.item()),vl))
        if vl < bestloss-1e-5:
            bestloss=vl; wait=0; best={k:v.detach().clone() for k,v in model.state_dict().items()}; best_epoch=epoch
        else:
            wait+=1
            if wait>=patience: break
    model.load_state_dict(best)
    return model,best_epoch,pd.DataFrame(history,columns=['epoch','train_loss','val_loss'])

def fit_nn_fixed(X,y,hidden,dropout,wd,seed,epochs,lr=0.02):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=Net(X.shape[1],hidden,dropout)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
    pos=(y==1).sum(); neg=(y==0).sum(); posw=float(neg/max(pos,1))
    crit=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posw,dtype=torch.float32))
    xt=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    hist=[]
    for e in range(1,int(epochs)+1):
        model.train(); opt.zero_grad(); l=crit(model(xt),yt); l.backward(); opt.step(); hist.append((e,float(l.item())))
    return model,pd.DataFrame(hist,columns=['epoch','train_loss'])

def predict_nn(model,X):
    model.eval()
    with torch.no_grad(): return torch.sigmoid(model(torch.tensor(X,dtype=torch.float32))).cpu().numpy()

def group_indices(meta):
    return [np.where(meta['season_end'].values==s)[0] for s in sorted(meta['season_end'].unique())]

def group_ce_loss(model, x_tensor, y_np, groups):
    scores=model(x_tensor); losses=[]
    for idx in groups:
        ii=torch.tensor(idx,dtype=torch.long)
        target=int(np.where(y_np[idx]==1)[0][0])
        losses.append(nn.functional.cross_entropy(scores[ii].unsqueeze(0),torch.tensor([target],dtype=torch.long)))
    return torch.stack(losses).mean()

def train_group_nn(Xtr,ytr,meta_tr,Xv,yv,meta_v,hidden,dropout,wd,seed,max_epochs=350,patience=35,lr=0.02):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=Net(Xtr.shape[1],hidden,dropout)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
    xt=torch.tensor(Xtr,dtype=torch.float32); xv=torch.tensor(Xv,dtype=torch.float32)
    tg=group_indices(meta_tr); vg=group_indices(meta_v)
    best=None; bestloss=float('inf'); wait=0; history=[]; best_epoch=1
    for epoch in range(1,max_epochs+1):
        model.train(); opt.zero_grad(); loss=group_ce_loss(model,xt,ytr,tg); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl=float(group_ce_loss(model,xv,yv,vg).item())
        history.append((epoch,float(loss.item()),vl))
        if vl < bestloss-1e-5:
            bestloss=vl; wait=0; best={k:v.detach().clone() for k,v in model.state_dict().items()}; best_epoch=epoch
        else:
            wait+=1
            if wait>=patience: break
    model.load_state_dict(best)
    return model,best_epoch,pd.DataFrame(history,columns=['epoch','train_loss','val_loss'])

def predict_group_nn(model,X,meta):
    model.eval(); out=np.zeros(len(X),dtype=float)
    with torch.no_grad(): scores=model(torch.tensor(X,dtype=torch.float32)).cpu().numpy()
    for idx in group_indices(meta):
        z=scores[idx]; ez=np.exp(z-z.max()); out[idx]=ez/ez.sum()
    return out

# EDA plots
plt.figure(figsize=(7,4))
counts=df.groupby(['award','winner']).size().unstack(fill_value=0).loc[AWARDS]
counts.columns=['Non-winner','Winner']
counts.plot(kind='bar',ax=plt.gca())
plt.title('Candidate-level class distribution (10 seasons, top 5 candidates)'); plt.ylabel('Rows'); plt.xlabel('Award'); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(FIG/'class_distribution.png',dpi=180); plt.close()

corr=df[FEATURES+['winner','vote_share']].corr(numeric_only=True)
plt.figure(figsize=(10,8)); im=plt.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1); plt.colorbar(im,fraction=0.046,pad=0.04)
plt.xticks(range(len(corr)),corr.columns,rotation=70,ha='right',fontsize=8); plt.yticks(range(len(corr)),corr.columns,fontsize=8); plt.title('Feature correlation matrix'); plt.tight_layout()
plt.savefig(FIG/'feature_correlations.png',dpi=180); plt.close()

all_metrics=[]; pred_rows=[]; coef_rows=[]; nn_grid_rows=[]; logistic_grid_rows=[]; selected_configs={}

for award in AWARDS:
    adf=df[df.award==award].copy().reset_index(drop=True)
    train=adf[adf.season_end.isin(TRAIN_ENDS)].copy()
    val=adf[adf.season_end.isin(VAL_ENDS)].copy()
    test=adf[adf.season_end.isin(TEST_ENDS)].copy()
    imp,sc,(Xtr,Xv,Xte)=fit_preprocess(train,[val,test])
    ytr=train.winner.values.astype(int); yv=val.winner.values.astype(int); yte=test.winner.values.astype(int)

    # Logistic regression tuning
    log_candidates=[]
    for C in [0.01,0.03,0.1,0.3,1,3,10,30]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=5000,solver='liblinear',random_state=42)
        m.fit(Xtr,ytr); pv=m.predict_proba(Xv)[:,1]
        met=eval_probs(val,pv); met.update({'award':award,'C':C})
        log_candidates.append((met,m))
        logistic_grid_rows.append(met.copy())
    log_candidates.sort(key=lambda z:(z[0]['mrr'],z[0]['top1'],z[0]['pr_auc'],-z[0]['log_loss']),reverse=True)
    bestC=log_candidates[0][0]['C']
    # Final logistic on train+val with preprocess refit
    trv=adf[adf.season_end.isin(TRAIN_ENDS+VAL_ENDS)].copy()
    impf=SimpleImputer(strategy='median'); scf=StandardScaler(); Xtrv=scf.fit_transform(impf.fit_transform(trv[FEATURES])); Xtest=scf.transform(impf.transform(test[FEATURES]))
    logf=LogisticRegression(C=bestC,class_weight='balanced',max_iter=5000,solver='liblinear',random_state=42)
    logf.fit(Xtrv,trv.winner.values.astype(int)); plog=logf.predict_proba(Xtest)[:,1]
    lmet=eval_probs(test,plog); lmet.update({'award':award,'model':'Logistic Regression'}); all_metrics.append(lmet)
    for f,c in zip(FEATURES,logf.coef_[0]): coef_rows.append({'award':award,'feature':f,'coefficient':float(c)})
    for i,(_,r) in enumerate(test.iterrows()):
        pred_rows.append({'award':award,'model':'Logistic Regression','season':r.season,'season_end':int(r.season_end),'player':r.player,'actual_rank':int(r['rank']),'winner':int(r.winner),'vote_share':float(r.vote_share),'probability':float(plog[i])})

    # NN hyperparameter grid with repeated seeds, validation metric average
    configs=[]
    architectures={'small':(16,), 'medium':(32,16), 'large':(64,32,16)}
    for cap,hidden in architectures.items():
        for dropout in [0.0,0.3]:
            for wd in [0.0,1e-3]:
                seed_metrics=[]; epochs=[]
                for seed in SEEDS:
                    mod,be,_=train_group_nn(Xtr,ytr,train,Xv,yv,val,hidden,dropout,wd,seed)
                    pv=predict_group_nn(mod,Xv,val); mm=eval_probs(val,pv); seed_metrics.append(mm); epochs.append(be)
                rec={'award':award,'capacity':cap,'hidden':'-'.join(map(str,hidden)),'dropout':dropout,'weight_decay':wd,
                     'val_mrr':float(np.mean([m['mrr'] for m in seed_metrics])),
                     'val_top1':float(np.mean([m['top1'] for m in seed_metrics])),
                     'val_pr_auc':float(np.mean([m['pr_auc'] for m in seed_metrics])),
                     'val_roc_auc':float(np.mean([m['roc_auc'] for m in seed_metrics])),
                     'val_log_loss':float(np.mean([m['log_loss'] for m in seed_metrics])),
                     'median_best_epoch':int(np.median(epochs))}
                nn_grid_rows.append(rec.copy()); configs.append(rec)
    configs.sort(key=lambda r:(r['val_mrr'],r['val_top1'],r['val_pr_auc'],-r['val_log_loss']),reverse=True)
    best=configs[0]; selected_configs[award]=best
    hidden=tuple(int(x) for x in best['hidden'].split('-'))
    # Final NN: fit on the training seasons only and use validation seasons for early stopping; test stays untouched.
    nnf,best_epoch,final_history=train_group_nn(Xtr,ytr,train,Xv,yv,val,hidden,best['dropout'],best['weight_decay'],42)
    pnn=predict_group_nn(nnf,Xte,test)
    nmet=eval_probs(test,pnn); nmet.update({'award':award,'model':'Feedforward Neural Network'}); all_metrics.append(nmet)
    for i,(_,r) in enumerate(test.iterrows()):
        pred_rows.append({'award':award,'model':'Feedforward Neural Network','season':r.season,'season_end':int(r.season_end),'player':r.player,'actual_rank':int(r['rank']),'winner':int(r.winner),'vote_share':float(r.vote_share),'probability':float(pnn[i])})

    # Selected configuration training curve.
    ch=final_history; be=best_epoch
    plt.figure(figsize=(7,4)); plt.plot(ch.epoch,ch.train_loss,label='Training loss'); plt.plot(ch.epoch,ch.val_loss,label='Validation loss'); plt.axvline(be,linestyle='--',linewidth=1,label=f'Best epoch={be}')
    plt.xlabel('Epoch'); plt.ylabel('Season-level softmax cross-entropy'); plt.title(f'{award}: selected neural-network training curve'); plt.legend(); plt.tight_layout(); plt.savefig(FIG/f'training_curve_{award}.png',dpi=180); plt.close()

metrics_df=pd.DataFrame(all_metrics)
pred_df=pd.DataFrame(pred_rows)
coef_df=pd.DataFrame(coef_rows)
ng=pd.DataFrame(nn_grid_rows); lg=pd.DataFrame(logistic_grid_rows)
metrics_df.to_csv(RESULTS/'test_metrics.csv',index=False)
pred_df.to_csv(RESULTS/'test_predictions.csv',index=False)
coef_df.to_csv(RESULTS/'logistic_coefficients.csv',index=False)
ng.to_csv(RESULTS/'nn_validation_grid.csv',index=False)
lg.to_csv(RESULTS/'logistic_validation_grid.csv',index=False)
with open(RESULTS/'selected_nn_configs.json','w') as f: json.dump(selected_configs,f,indent=2)

# Season-level ranked predictions summary
ranked=[]
for (award,model,season),g in pred_df.groupby(['award','model','season']):
    gs=g.sort_values('probability',ascending=False).reset_index(drop=True)
    for i,r in gs.iterrows():
        ranked.append({'award':award,'model':model,'season':season,'predicted_rank':i+1,'player':r.player,'probability':r.probability,'actual_rank':r.actual_rank,'winner':r.winner,'vote_share':r.vote_share})
pd.DataFrame(ranked).to_csv(RESULTS/'test_rankings.csv',index=False)

# Metrics plot
plotm=metrics_df.pivot(index='award',columns='model',values='mrr').loc[AWARDS]
plt.figure(figsize=(8,4.5)); plotm.plot(kind='bar',ax=plt.gca(),ylim=(0,1.05)); plt.ylabel('Mean reciprocal rank (test)'); plt.xlabel('Award'); plt.title('Held-out 2018-19 and 2019-20 seasons'); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(FIG/'test_mrr_comparison.png',dpi=180); plt.close()
plot2=metrics_df.pivot(index='award',columns='model',values='top1').loc[AWARDS]
plt.figure(figsize=(8,4.5)); plot2.plot(kind='bar',ax=plt.gca(),ylim=(0,1.05)); plt.ylabel('Top-1 season accuracy'); plt.xlabel('Award'); plt.title('Winner ranked first on held-out seasons'); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(FIG/'test_top1_comparison.png',dpi=180); plt.close()

# Validation capacity / regularization plot: best MRR per capacity and dropout across weight decay, averaged awards
agg=ng.groupby(['capacity','dropout'],as_index=False)['val_mrr'].mean()
piv=agg.pivot(index='capacity',columns='dropout',values='val_mrr').reindex(['small','medium','large'])
plt.figure(figsize=(8,4.5)); piv.plot(kind='bar',ax=plt.gca(),ylim=(0,1.05)); plt.ylabel('Mean validation MRR across awards'); plt.xlabel('Network capacity'); plt.title('Capacity and dropout experiment'); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(FIG/'capacity_dropout_validation.png',dpi=180); plt.close()

# Weight-decay experiment marginal means
wd=ng.groupby('weight_decay',as_index=False)['val_mrr'].mean()
plt.figure(figsize=(7,4)); plt.plot(wd['weight_decay'].astype(str),wd['val_mrr'],marker='o'); plt.ylim(0,1.05); plt.xlabel('L2 weight decay'); plt.ylabel('Mean validation MRR across awards/configurations'); plt.title('Regularization experiment'); plt.tight_layout(); plt.savefig(FIG/'weight_decay_validation.png',dpi=180); plt.close()

# Feature importance: standardized logistic coefficients
for award in AWARDS:
    c=coef_df[coef_df.award==award].sort_values('coefficient')
    plt.figure(figsize=(7,5)); plt.barh(c.feature,c.coefficient); plt.axvline(0,linewidth=0.8); plt.xlabel('Standardized logistic coefficient'); plt.title(f'{award}: feature direction in final logistic model'); plt.tight_layout(); plt.savefig(FIG/f'feature_importance_{award}.png',dpi=180); plt.close()

# Candidate example prediction plots for each award/season using NN
for award in AWARDS:
    for season in ['2018-19','2019-20']:
        g=pred_df[(pred_df.award==award)&(pred_df.model=='Feedforward Neural Network')&(pred_df.season==season)].sort_values('probability')
        plt.figure(figsize=(7,4)); plt.barh(g.player,g.probability); plt.xlabel('Predicted winner probability'); plt.title(f'{award} neural-network ranking, {season}'); plt.tight_layout(); plt.savefig(FIG/f'predictions_{award}_{season.replace("-","")}.png',dpi=180); plt.close()

# Data summary table
dsummary=df.groupby('award').agg(candidate_rows=('player','size'),seasons=('season','nunique'),winners=('winner','sum'),mean_vote_share=('vote_share','mean')).reset_index()
dsummary.to_csv(RESULTS/'data_summary.csv',index=False)

# Text summary
print('\nTEST METRICS')
print(metrics_df.round(3).to_string(index=False))
print('\nSELECTED NN CONFIGS')
print(json.dumps(selected_configs,indent=2))
print('\nTEST TOP PREDICTIONS')
r=pd.DataFrame(ranked)
print(r[r.predicted_rank==1][['award','model','season','player','actual_rank','probability']].sort_values(['award','model','season']).to_string(index=False))
