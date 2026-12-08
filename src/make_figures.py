from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures'; RES=ROOT/'results'; DATA=ROOT/'data'
FIG.mkdir(exist_ok=True)

# Workflow diagram
fig,ax=plt.subplots(figsize=(10,2.8)); ax.axis('off')
labels=['Full-league\nplayer-seasons','Pre-vote\neligibility','Rolling chronological\nmodel selection','Final refit on\n2001-2017','Held-out ranking\n2018-2020']
xs=np.linspace(.09,.91,len(labels))
for x,label in zip(xs,labels):
    box=FancyBboxPatch((x-.085,.36),.17,.30,boxstyle='round,pad=0.02',linewidth=1.2,facecolor='white')
    ax.add_patch(box); ax.text(x,.51,label,ha='center',va='center',fontsize=10)
for a,b in zip(xs[:-1],xs[1:]): ax.annotate('',xy=(b-.09,.51),xytext=(a+.09,.51),arrowprops=dict(arrowstyle='->',lw=1.2))
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_title('Full-league experimental workflow',fontsize=13)
fig.tight_layout(); fig.savefig(FIG/'v3_workflow.png',dpi=180,bbox_inches='tight'); plt.close(fig)

# Time design
fig,ax=plt.subplots(figsize=(10,2.8));
years=list(range(2001,2021)); x=np.arange(len(years))
ax.scatter(x,[1]*len(x),s=90)
for i,y in enumerate(years): ax.text(i,0.93,str(y)[-2:],rotation=90,ha='center',va='top',fontsize=8)
ax.axvspan(-.5,11.5,alpha=.12); ax.text(5.5,1.14,'Initial history',ha='center',fontsize=10)
ax.axvspan(11.5,16.5,alpha=.20); ax.text(14,1.14,'Rolling validation\n2013-2017',ha='center',fontsize=10)
ax.axvspan(16.5,19.5,alpha=.28); ax.text(18,1.14,'Final held-out\n2018-2020',ha='center',fontsize=10)
ax.set_ylim(.75,1.35); ax.set_yticks([]); ax.set_xticks([]); ax.set_title('Chronological evaluation design')
for side in ['left','right','top','bottom']: ax.spines[side].set_visible(False)
fig.tight_layout(); fig.savefig(FIG/'v3_time_design.png',dpi=180,bbox_inches='tight'); plt.close(fig)

# MRR by award/model
m=pd.read_csv(RES/'v3_test_metrics.csv')
keep=['Logistic regression','Neural network']
rows=[]
for award in ['MVP','DPOY','ROTY']:
    g=m[m.award==award]
    for model in keep:
        rows.append([award,model,float(g[g.model==model].mrr.iloc[0])])
    h=g[g.model.str.startswith('Heuristic ')].iloc[0]
    rows.append([award,'Selected heuristic',float(h.mrr)])
    rows.append([award,'Random expectation',float(g[g.model=='Random expectation'].mrr.iloc[0])])
plot=pd.DataFrame(rows,columns=['award','model','mrr'])
models=['Random expectation','Selected heuristic','Logistic regression','Neural network']
awards=['MVP','DPOY','ROTY']; width=.19; xx=np.arange(3)
fig,ax=plt.subplots(figsize=(8,4.7))
for j,model in enumerate(models):
    vals=[plot[(plot.award==a)&(plot.model==model)].mrr.iloc[0] for a in awards]
    ax.bar(xx+(j-1.5)*width,vals,width,label=model)
ax.set_xticks(xx); ax.set_xticklabels(awards); ax.set_ylabel('Held-out MRR (2018-2020)'); ax.set_ylim(0,1.05); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG/'v3_award_mrr.png',dpi=180,bbox_inches='tight'); plt.close(fig)

# Aggregate bootstrap CIs
agg=pd.read_csv(RES/'v3_aggregate_test_metrics.csv')
agg=agg[agg.model.isin(['Selected heuristic','Logistic regression','Neural network'])].copy()
order=['Selected heuristic','Logistic regression','Neural network']; agg=agg.set_index('model').loc[order].reset_index()
y=np.arange(len(agg)); x=agg.mrr.to_numpy(); lo=x-agg.mrr_lo.to_numpy(); hi=agg.mrr_hi.to_numpy()-x
fig,ax=plt.subplots(figsize=(7,3.8)); ax.errorbar(x,y,xerr=np.vstack([lo,hi]),fmt='o',capsize=4)
ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlim(0,1.02); ax.set_xlabel('Aggregate MRR with season-bootstrap 95% interval'); ax.grid(axis='x',alpha=.25)
fig.tight_layout(); fig.savefig(FIG/'v3_mrr_uncertainty.png',dpi=180,bbox_inches='tight'); plt.close(fig)

# Missing team win-pct audit
D=pd.read_csv(DATA/'nba_award_full_league_2001_2020.csv')
miss=D.groupby('award').team_win_pct.apply(lambda s:s.isna().mean()*100).reindex(['MVP','DPOY','ROTY'])
fig,ax=plt.subplots(figsize=(6.5,3.8)); ax.bar(miss.index,miss.values); ax.set_ylabel('Rows with missing team win %'); ax.set_ylim(0,max(6,miss.max()+1));
for i,v in enumerate(miss.values): ax.text(i,v+.12,f'{v:.1f}%',ha='center',fontsize=9)
fig.tight_layout(); fig.savefig(FIG/'v3_team_win_missingness.png',dpi=180,bbox_inches='tight'); plt.close(fig)

print('Wrote V3 figures to',FIG)
