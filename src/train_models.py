from pathlib import Path
import json, random, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'nba_award_full_league_2001_2020.csv'
RESULTS = ROOT/'results'; FIG = ROOT/'figures'
RESULTS.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

FEATURES = ['age','G','GS','MP','PTS','TRB','AST','STL','BLK','FG_pct','TP_pct','FT_pct',
            'PER','TS_pct','OWS','DWS','WS','WS48','OBPM','DBPM','BPM','VORP','USG_pct','team_win_pct']
AWARDS=['MVP','DPOY','ROTY']
DEV_ENDS=list(range(2001,2018))
TEST_ENDS=[2018,2019,2020]
ROLL_VAL_ENDS=list(range(2013,2018))
LOG_C_GRID=[0.003,0.01,0.03,0.1,0.3,1,3]
SEEDS=[42]
FINAL_SEEDS=[7,42,101,202,303]
NN_CONFIGS=[
    ('small',(16,),0.0,0.0),
    ('small_reg',(16,),0.3,1e-3),
    ('medium_reg',(32,16),0.3,1e-3),
    ('large_reg',(64,32,16),0.3,1e-3),
]
LR=0.01
HEURISTICS={
    'MVP':['PTS','WS','WS48','PER','BPM','VORP','team_win_pct'],
    'DPOY':['DWS','DBPM','BLK','STL','team_win_pct','WS48','BPM'],
    'ROTY':['PTS','WS','WS48','PER','BPM','VORP','MP'],
}

torch.set_num_threads(1)
random.seed(42); np.random.seed(42); torch.manual_seed(42)
df=pd.read_csv(DATA)


def fit_preprocess(train_df, others):
    imp=SimpleImputer(strategy='median')
    sc=StandardScaler()
    Xtr=sc.fit_transform(imp.fit_transform(train_df[FEATURES]))
    out=[Xtr]
    for d in others:
        out.append(sc.transform(imp.transform(d[FEATURES])))
    return imp,sc,out


def ranking_rows(meta,scores):
    tmp=meta[['award','season_end','season','player','winner']].copy().reset_index(drop=True)
    tmp['score']=np.asarray(scores,float)
    rows=[]
    for (award,sy),g in tmp.groupby(['award','season_end'],sort=True):
        gs=g.sort_values('score',ascending=False).reset_index(drop=True)
        loc=np.where(gs.winner.to_numpy(int)==1)[0]
        if len(loc)!=1: raise ValueError(f'{award} {sy}: expected one winner')
        r=int(loc[0]+1); n=len(gs)
        rows.append({'award':award,'season_end':int(sy),'season':g.season.iloc[0],
                     'winner_rank':r,'candidate_count':n,'top1':int(r==1),'top3':int(r<=3),
                     'top5':int(r<=5),'mrr':1/r,
                     'percentile_rank':1-(r-1)/max(n-1,1)})
    return pd.DataFrame(rows)


def summarize(meta,scores):
    rr=ranking_rows(meta,scores)
    y=meta.winner.to_numpy(int); s=np.asarray(scores,float)
    out={'top1':rr.top1.mean(),'top3':rr.top3.mean(),'top5':rr.top5.mean(),
         'mrr':rr.mrr.mean(),'mean_winner_rank':rr.winner_rank.mean(),
         'percentile_rank':rr.percentile_rank.mean()}
    try: out['roc_auc']=float(roc_auc_score(y,s))
    except Exception: out['roc_auc']=np.nan
    try: out['pr_auc']=float(average_precision_score(y,s))
    except Exception: out['pr_auc']=np.nan
    return out,rr


def random_expected(meta):
    rows=[]
    for (award,sy),g in meta.groupby(['award','season_end']):
        n=len(g); H=sum(1/k for k in range(1,n+1))
        rows.append({'award':award,'season_end':int(sy),'season':g.season.iloc[0],
                     'winner_rank':(n+1)/2,'candidate_count':n,'top1':1/n,
                     'top3':min(3,n)/n,'top5':min(5,n)/n,'mrr':H/n,'percentile_rank':0.5})
    rr=pd.DataFrame(rows)
    return {'top1':rr.top1.mean(),'top3':rr.top3.mean(),'top5':rr.top5.mean(),'mrr':rr.mrr.mean(),
            'mean_winner_rank':rr.winner_rank.mean(),'percentile_rank':rr.percentile_rank.mean(),
            'roc_auc':0.5,'pr_auc':meta.winner.mean()},rr


def group_indices(meta):
    arr=meta.season_end.to_numpy()
    return [np.where(arr==s)[0] for s in sorted(meta.season_end.unique())]


class Net(nn.Module):
    def __init__(self,nin,hidden,dropout):
        super().__init__(); layers=[]; d=nin
        for h in hidden:
            layers += [nn.Linear(d,h),nn.ReLU()]
            if dropout>0: layers.append(nn.Dropout(dropout))
            d=h
        layers.append(nn.Linear(d,1)); self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x).squeeze(1)


def group_ce(model,Xt,y,meta):
    scores=model(Xt); losses=[]
    for idx in group_indices(meta):
        ii=torch.tensor(idx,dtype=torch.long)
        pos=np.where(y[idx]==1)[0]
        if len(pos)!=1: raise ValueError('Each season must have one winner')
        target=torch.tensor([int(pos[0])],dtype=torch.long)
        losses.append(nn.functional.cross_entropy(scores[ii].unsqueeze(0),target))
    return torch.stack(losses).mean()


def train_early(Xtr,ytr,mtr,Xv,yv,mv,hidden,dropout,wd,seed,max_epochs=60,patience=8):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=Net(Xtr.shape[1],hidden,dropout); opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=wd)
    xt=torch.tensor(Xtr,dtype=torch.float32); xv=torch.tensor(Xv,dtype=torch.float32)
    best=None; best_loss=float('inf'); best_epoch=1; wait=0
    for ep in range(1,max_epochs+1):
        model.train(); opt.zero_grad(); loss=group_ce(model,xt,ytr,mtr); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl=float(group_ce(model,xv,yv,mv).item())
        if vl < best_loss-1e-5:
            best_loss=vl; best_epoch=ep; wait=0; best={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            wait+=1
            if wait>=patience: break
    model.load_state_dict(best)
    return model,best_epoch


def train_fixed(X,y,meta,hidden,dropout,wd,seed,epochs):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=Net(X.shape[1],hidden,dropout); opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=wd)
    xt=torch.tensor(X,dtype=torch.float32)
    for _ in range(max(1,int(epochs))):
        model.train(); opt.zero_grad(); loss=group_ce(model,xt,y,meta); loss.backward(); opt.step()
    return model


def predict_group(model,X,meta):
    model.eval()
    with torch.no_grad(): raw=model(torch.tensor(X,dtype=torch.float32)).cpu().numpy()
    out=np.zeros_like(raw,float)
    for idx in group_indices(meta):
        z=raw[idx]; ez=np.exp(z-z.max()); out[idx]=ez/ez.sum()
    return out


def rolling_folds(adf):
    folds=[]
    for vy in ROLL_VAL_ENDS:
        tr=adf[adf.season_end<vy].copy().reset_index(drop=True)
        va=adf[adf.season_end==vy].copy().reset_index(drop=True)
        if tr.season_end.nunique()>=8 and len(va): folds.append((vy,tr,va))
    return folds


def bootstrap_groups(rr,metric,B=10000,seed=42):
    vals=rr[metric].to_numpy(float); rng=np.random.default_rng(seed); n=len(vals)
    sims=np.array([rng.choice(vals,size=n,replace=True).mean() for _ in range(B)])
    return float(np.quantile(sims,.025)),float(np.quantile(sims,.975))

# Audit dataset
assert df.groupby(['award','season_end']).winner.sum().eq(1).all()
assert set(df.season_end.unique())==set(range(2001,2021))

log_grid=[]; nn_grid=[]; heuristic_grid=[]; selected={}; rolling_selected=[]

for award in AWARDS:
    adf=df[df.award==award].copy().reset_index(drop=True)
    dev=adf[adf.season_end.isin(DEV_ENDS)].copy().reset_index(drop=True)
    folds=rolling_folds(dev)

    # Simple heuristic chosen only on rolling validation years.
    hrec=[]
    for feat in HEURISTICS[award]:
        vals=[]
        for vy,tr,va in folds:
            scores=va[feat].copy()
            med=tr[feat].median(); scores=scores.fillna(med)
            met,_=summarize(va,scores)
            heuristic_grid.append({'award':award,'val_year':vy,'feature':feat,**met})
            vals.append(met)
        hrec.append({'feature':feat,'mrr':np.mean([x['mrr'] for x in vals]),'top1':np.mean([x['top1'] for x in vals]),
                     'top5':np.mean([x['top5'] for x in vals])})
    best_h=sorted(hrec,key=lambda x:(x['mrr'],x['top1'],x['top5']),reverse=True)[0]

    # Logistic model selection.
    crec=[]
    for C in LOG_C_GRID:
        vals=[]
        for vy,tr,va in folds:
            _,_,(Xtr,Xv)=fit_preprocess(tr,[va])
            m=LogisticRegression(C=C,class_weight='balanced',max_iter=5000,solver='liblinear',random_state=42)
            m.fit(Xtr,tr.winner.astype(int)); p=m.predict_proba(Xv)[:,1]
            met,_=summarize(va,p); log_grid.append({'award':award,'val_year':vy,'C':C,**met}); vals.append(met)
        crec.append({'C':C,'mrr':np.mean([x['mrr'] for x in vals]),'top1':np.mean([x['top1'] for x in vals]),
                     'top5':np.mean([x['top5'] for x in vals]),'pr_auc':np.mean([x['pr_auc'] for x in vals])})
    bestC=sorted(crec,key=lambda x:(x['mrr'],x['top1'],x['top5'],x['pr_auc']),reverse=True)[0]['C']

    # Neural selection.
    nrecs=[]
    for cap,hidden,dropout,wd in NN_CONFIGS:
        vals=[]; eps=[]
        for vy,tr,va in folds:
            _,_,(Xtr,Xv)=fit_preprocess(tr,[va]); ytr=tr.winner.to_numpy(int); yv=va.winner.to_numpy(int)
            for seed in SEEDS:
                mod,be=train_early(Xtr,ytr,tr,Xv,yv,va,hidden,dropout,wd,seed)
                p=predict_group(mod,Xv,va); met,_=summarize(va,p)
                nn_grid.append({'award':award,'val_year':vy,'capacity':cap,'hidden':'-'.join(map(str,hidden)),
                                'dropout':dropout,'weight_decay':wd,'seed':seed,'best_epoch':be,**met})
                vals.append(met); eps.append(be)
        nrecs.append({'capacity':cap,'hidden':'-'.join(map(str,hidden)),'dropout':dropout,'weight_decay':wd,
                      'mrr':np.mean([x['mrr'] for x in vals]),'top1':np.mean([x['top1'] for x in vals]),
                      'top5':np.mean([x['top5'] for x in vals]),'pr_auc':np.mean([x['pr_auc'] for x in vals]),
                      'median_epoch':int(np.median(eps))})
    best=sorted(nrecs,key=lambda x:(x['mrr'],x['top1'],x['top5'],x['pr_auc']),reverse=True)[0]
    selected[award]={'heuristic':best_h['feature'],'logistic_C':bestC,**best}

    # Save selected rolling performance by year.
    for vy,tr,va in folds:
        # heuristic
        hs=va[best_h['feature']].fillna(tr[best_h['feature']].median())
        hm,_=summarize(va,hs); rolling_selected.append({'award':award,'val_year':vy,'model':'Heuristic '+best_h['feature'],**hm})
        # logistic
        _,_,(Xtr,Xv)=fit_preprocess(tr,[va])
        lm=LogisticRegression(C=bestC,class_weight='balanced',max_iter=5000,solver='liblinear',random_state=42)
        lm.fit(Xtr,tr.winner.astype(int)); lp=lm.predict_proba(Xv)[:,1]
        mm,_=summarize(va,lp); rolling_selected.append({'award':award,'val_year':vy,'model':'Logistic regression',**mm})
        # NN ensemble selection seeds, using fold-specific early stop
        ps=[]
        for seed in SEEDS:
            mod,_=train_early(Xtr,tr.winner.to_numpy(int),tr,Xv,va.winner.to_numpy(int),va,
                              tuple(map(int,best['hidden'].split('-'))),best['dropout'],best['weight_decay'],seed)
            ps.append(predict_group(mod,Xv,va))
        nm,_=summarize(va,np.mean(ps,axis=0)); rolling_selected.append({'award':award,'val_year':vy,'model':'Neural network',**nm})

# Final held-out test, same development history for both learned models.
test_metrics=[]; test_rankings=[]; test_predictions=[]; coefs=[]
for award in AWARDS:
    adf=df[df.award==award].copy().reset_index(drop=True)
    dev=adf[adf.season_end.isin(DEV_ENDS)].copy().reset_index(drop=True)
    test=adf[adf.season_end.isin(TEST_ENDS)].copy().reset_index(drop=True)
    sel=selected[award]
    imp,sc,(Xd,Xt)=fit_preprocess(dev,[test])

    # Random expectation
    rm,rr=random_expected(test); test_metrics.append({'award':award,'model':'Random expectation',**rm}); rr['model']='Random expectation'; test_rankings.append(rr)

    # Selected simple baseline
    hf=sel['heuristic']; hs=test[hf].fillna(dev[hf].median()).to_numpy(float)
    hm,hr=summarize(test,hs); test_metrics.append({'award':award,'model':'Heuristic '+hf,**hm}); hr['model']='Heuristic '+hf; test_rankings.append(hr)

    # Logistic
    lm=LogisticRegression(C=sel['logistic_C'],class_weight='balanced',max_iter=5000,solver='liblinear',random_state=42)
    lm.fit(Xd,dev.winner.astype(int)); lp=lm.predict_proba(Xt)[:,1]
    lmtr,lrr=summarize(test,lp); test_metrics.append({'award':award,'model':'Logistic regression',**lmtr}); lrr['model']='Logistic regression'; test_rankings.append(lrr)
    for f,c in zip(FEATURES,lm.coef_[0]): coefs.append({'award':award,'feature':f,'coefficient':float(c)})

    # Fixed final NN epoch selected only from rolling validation records for chosen config.
    ng=pd.DataFrame(nn_grid)
    mask=(ng.award==award)&(ng.capacity==sel['capacity'])&(ng.dropout==sel['dropout'])&(ng.weight_decay==sel['weight_decay'])
    epoch=int(np.median(ng.loc[mask,'best_epoch']))
    hidden=tuple(map(int,sel['hidden'].split('-')))
    probs=[]
    for seed in FINAL_SEEDS:
        mod=train_fixed(Xd,dev.winner.to_numpy(int),dev,hidden,sel['dropout'],sel['weight_decay'],seed,epoch)
        probs.append(predict_group(mod,Xt,test))
    npred=np.mean(probs,axis=0)
    nm,nrr=summarize(test,npred); test_metrics.append({'award':award,'model':'Neural network',**nm}); nrr['model']='Neural network'; test_rankings.append(nrr)

    pred=test[['award','season_end','season','player','winner','team','PTS','WS','WS48','BPM','DWS','DBPM','team_win_pct']].copy()
    pred['logistic_score']=lp; pred['nn_probability']=npred; pred['heuristic_feature']=hf; pred['heuristic_score']=hs
    test_predictions.append(pred)

# Outputs
pd.DataFrame(log_grid).to_csv(RESULTS/'v3_logistic_rolling_grid.csv',index=False)
pd.DataFrame(nn_grid).to_csv(RESULTS/'v3_nn_rolling_grid.csv',index=False)
pd.DataFrame(heuristic_grid).to_csv(RESULTS/'v3_heuristic_rolling_grid.csv',index=False)
pd.DataFrame(rolling_selected).to_csv(RESULTS/'v3_rolling_selected_metrics.csv',index=False)
pd.DataFrame(test_metrics).to_csv(RESULTS/'v3_test_metrics.csv',index=False)
all_rr=pd.concat(test_rankings,ignore_index=True); all_rr.to_csv(RESULTS/'v3_test_rankings.csv',index=False)
pd.concat(test_predictions,ignore_index=True).to_csv(RESULTS/'v3_test_predictions.csv',index=False)
pd.DataFrame(coefs).to_csv(RESULTS/'v3_logistic_coefficients.csv',index=False)
with open(RESULTS/'v3_selected_configs.json','w') as f: json.dump(selected,f,indent=2)

# Aggregate across nine award-seasons for each model label class.
agg=[]
for model,g in all_rr.groupby('model'):
    # Model names differ for heuristics by award, so combine all heuristic labels separately below.
    if model.startswith('Heuristic '): continue
    rec={'model':model,'groups':len(g)}
    for metric in ['top1','top3','top5','mrr','percentile_rank']:
        rec[metric]=g[metric].mean(); lo,hi=bootstrap_groups(g,metric); rec[metric+'_lo']=lo; rec[metric+'_hi']=hi
    agg.append(rec)
# Combine selected heuristics across awards.
hg=all_rr[all_rr.model.str.startswith('Heuristic ')].copy()
rec={'model':'Selected heuristic','groups':len(hg)}
for metric in ['top1','top3','top5','mrr','percentile_rank']:
    rec[metric]=hg[metric].mean(); lo,hi=bootstrap_groups(hg,metric); rec[metric+'_lo']=lo; rec[metric+'_hi']=hi
agg.append(rec)
pd.DataFrame(agg).to_csv(RESULTS/'v3_aggregate_test_metrics.csv',index=False)

# Figures
plt.figure(figsize=(8,4.5))
am=pd.DataFrame(agg).sort_values('mrr',ascending=False)
plt.bar(am.model,am.mrr)
plt.ylabel('Mean reciprocal rank (9 held-out award-seasons)'); plt.xticks(rotation=20,ha='right'); plt.tight_layout()
plt.savefig(FIG/'v3_aggregate_mrr.png',dpi=180); plt.close()

plt.figure(figsize=(8,4.5))
for model,g in pd.DataFrame(rolling_selected).groupby('model'):
    if model.startswith('Heuristic '): continue
    s=g.groupby('val_year').mrr.mean(); plt.plot(s.index,s.values,marker='o',label=model)
plt.ylabel('Mean validation MRR across awards'); plt.xlabel('Rolling validation season end'); plt.legend(); plt.tight_layout()
plt.savefig(FIG/'v3_rolling_validation.png',dpi=180); plt.close()

# Candidate counts plot
cc=df.groupby(['award','season_end']).size().reset_index(name='candidates')
plt.figure(figsize=(8,4.5))
for a,g in cc.groupby('award'): plt.plot(g.season_end,g.candidates,marker='o',label=a)
plt.xlabel('Season end year'); plt.ylabel('Eligible players in primary candidate pool'); plt.legend(); plt.tight_layout()
plt.savefig(FIG/'v3_candidate_pool_sizes.png',dpi=180); plt.close()

# Feature coefficient plots
cdf=pd.DataFrame(coefs)
for a in AWARDS:
    g=cdf[cdf.award==a].sort_values('coefficient')
    plt.figure(figsize=(7,6)); plt.barh(g.feature,g.coefficient); plt.xlabel('Standardized logistic coefficient'); plt.title(a+' logistic feature direction'); plt.tight_layout()
    plt.savefig(FIG/f'v3_feature_coefficients_{a}.png',dpi=180); plt.close()

# Winner rank by test season/model for learned + selected heuristic.
tr=all_rr[~all_rr.model.eq('Random expectation')].copy()
plt.figure(figsize=(9,5))
for model,g in tr.groupby('model'):
    if model.startswith('Heuristic '): continue
    # mean across awards by year
    s=g.groupby('season_end').winner_rank.mean(); plt.plot(s.index,s.values,marker='o',label=model)
plt.gca().invert_yaxis(); plt.ylabel('Mean winner rank across awards (lower is better)'); plt.xlabel('Season end year'); plt.legend(); plt.tight_layout()
plt.savefig(FIG/'v3_test_winner_rank_by_year.png',dpi=180); plt.close()

# Summary text
print('Selected configs:')
print(json.dumps(selected,indent=2))
print('\nHeld-out metrics:')
print(pd.DataFrame(test_metrics).to_string(index=False))
print('\nAggregate:')
print(pd.DataFrame(agg).sort_values('mrr',ascending=False).to_string(index=False))
