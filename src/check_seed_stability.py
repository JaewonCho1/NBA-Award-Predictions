from pathlib import Path
import json, random
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'nba_award_full_league_2001_2020.csv'
RES=ROOT/'results'
FEATURES=['age','G','GS','MP','PTS','TRB','AST','STL','BLK','FG_pct','TP_pct','FT_pct','PER','TS_pct','OWS','DWS','WS','WS48','OBPM','DBPM','BPM','VORP','USG_pct','team_win_pct']
VALS=range(2013,2018); SEEDS=[7,42,101]; LR=.01
D=pd.read_csv(DATA); SEL=json.load(open(RES/'v3_selected_configs.json'))
torch.set_num_threads(1)

def prep(tr,va):
    imp=SimpleImputer(strategy='median'); sc=StandardScaler(); Xtr=sc.fit_transform(imp.fit_transform(tr[FEATURES])); Xv=sc.transform(imp.transform(va[FEATURES])); return Xtr,Xv

def inds(meta):
    a=meta.season_end.to_numpy(); return [np.where(a==s)[0] for s in sorted(meta.season_end.unique())]
class Net(nn.Module):
    def __init__(self,n,hidden,drop):
        super().__init__(); L=[]; d=n
        for h in hidden:
            L += [nn.Linear(d,h),nn.ReLU()]
            if drop: L.append(nn.Dropout(drop))
            d=h
        L.append(nn.Linear(d,1)); self.net=nn.Sequential(*L)
    def forward(self,x): return self.net(x).squeeze(1)
def loss(model,xt,y,m):
    s=model(xt); ls=[]
    for idx in inds(m):
        ii=torch.tensor(idx,dtype=torch.long); pos=int(np.where(y[idx]==1)[0][0]); ls.append(nn.functional.cross_entropy(s[ii].unsqueeze(0),torch.tensor([pos])))
    return torch.stack(ls).mean()
def fit(tr,va,hidden,drop,wd,seed,maxep=60,pat=8):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); Xtr,Xv=prep(tr,va); y=tr.winner.to_numpy(int); yv=va.winner.to_numpy(int)
    m=Net(Xtr.shape[1],hidden,drop); opt=torch.optim.Adam(m.parameters(),lr=LR,weight_decay=wd); xt=torch.tensor(Xtr,dtype=torch.float32); xv=torch.tensor(Xv,dtype=torch.float32)
    best=None; bl=1e9; wait=0
    for ep in range(maxep):
        m.train(); opt.zero_grad(); l=loss(m,xt,y,tr); l.backward(); opt.step(); m.eval()
        with torch.no_grad(): vl=float(loss(m,xv,yv,va))
        if vl<bl-1e-5: bl=vl; best={k:v.detach().clone() for k,v in m.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=pat: break
    m.load_state_dict(best); m.eval()
    with torch.no_grad(): raw=m(xv).numpy()
    # one validation season only
    rank=np.argsort(-raw); win=int(np.where(yv==1)[0][0]); r=int(np.where(rank==win)[0][0]+1)
    return r,1/r
rows=[]
for award in ['MVP','DPOY','ROTY']:
    ad=D[D.award==award].reset_index(drop=True); s=SEL[award]; hidden=tuple(map(int,s['hidden'].split('-')))
    for vy in VALS:
        tr=ad[ad.season_end<vy].reset_index(drop=True); va=ad[ad.season_end==vy].reset_index(drop=True)
        for seed in SEEDS:
            r,mrr=fit(tr,va,hidden,s['dropout'],s['weight_decay'],seed)
            rows.append({'award':award,'val_year':vy,'seed':seed,'winner_rank':r,'mrr':mrr})
out=pd.DataFrame(rows); out.to_csv(RES/'v3_nn_seed_stability.csv',index=False)
print(out.groupby('award').mrr.agg(['mean','std','min','max']).round(3))
print('\nBy seed:')
print(out.groupby(['award','seed']).mrr.mean().round(3))
