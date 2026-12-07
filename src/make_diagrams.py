from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)

# Workflow diagram
fig,ax=plt.subplots(figsize=(10,3.3)); ax.axis('off')
labels=['Basketball-Reference\naward tables','Leakage-safe\nfeature matrix','Chronological\ntrain / val / test','Logistic baseline\n+ feedforward NN','Ranking metrics\n+ error analysis']
xs=[0.02,0.22,0.42,0.62,0.82]
for x,label in zip(xs,labels):
    box=FancyBboxPatch((x,0.36),0.15,0.28,boxstyle='round,pad=0.02',transform=ax.transAxes,linewidth=1.2,facecolor='white')
    ax.add_patch(box); ax.text(x+0.075,0.50,label,ha='center',va='center',transform=ax.transAxes,fontsize=9)
for i in range(4):
    ax.add_patch(FancyArrowPatch((xs[i]+0.15,0.50),(xs[i+1],0.50),transform=ax.transAxes,arrowstyle='->',mutation_scale=14,linewidth=1.2))
ax.text(0.5,0.87,'Experimental workflow',ha='center',va='center',transform=ax.transAxes,fontsize=13,fontweight='bold')
plt.tight_layout(); plt.savefig(FIG/'workflow.png',dpi=180,bbox_inches='tight'); plt.close()

# Split timeline
seasons=['10-11','11-12','12-13','13-14','14-15','15-16','16-17','17-18','18-19','19-20']
vals=[0]*6+[1]*2+[2]*2
fig,ax=plt.subplots(figsize=(9,2.7))
for i,(s,v) in enumerate(zip(seasons,vals)):
    ax.bar(i,1,bottom=0,width=.82)
    ax.text(i,.5,s,rotation=90,ha='center',va='center',fontsize=9)
ax.set_xlim(-.7,len(seasons)-.3); ax.set_ylim(0,1); ax.set_yticks([]); ax.set_xticks([])
ax.text(2.5,1.035,'Training',ha='center',va='bottom',fontweight='bold',fontsize=10); ax.text(6.5,1.035,'Validation',ha='center',va='bottom',fontweight='bold',fontsize=10); ax.text(8.5,1.035,'Test',ha='center',va='bottom',fontweight='bold',fontsize=10)
for spine in ax.spines.values(): spine.set_visible(False)
plt.tight_layout(); plt.savefig(FIG/'season_split.png',dpi=180,bbox_inches='tight'); plt.close()
