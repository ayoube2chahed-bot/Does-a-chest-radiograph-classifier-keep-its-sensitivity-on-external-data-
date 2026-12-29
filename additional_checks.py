"""Further numbers quoted in the article: validation curve by epoch, local sample size, precision of a local threshold,
images flagged with NIH thresholds and with thresholds set on all VinDr-CXR images, and positive predictive value.

Usage: python additional_checks.py RESULTS_DIR
"""
import sys
import numpy as np,pandas as pd
from scipy.stats import beta,binom
R=sys.argv[1]+'/PJR_revision_2026-12-25/'; P=R+'analysis_package/analysis/plot_data/'
t=pd.read_csv(P+'training_curves.csv'); print(t.groupby(['architecture','epoch'])[['train_loss','val_macro_auroc']].mean().round(4).unstack(0)); print(t[t.selected].groupby('architecture').epoch.value_counts())
c=pd.read_csv(R+'results/coverage_per_run.csv'); c=c[c.run.str.startswith('split1')]; F=list(c.finding.unique()); m=c[c.labels=='majority']
print((m.pivot_table(index='finding',columns='arch',values=['fpr','fpr_at_local90','coverage'])*100).round(0))
for n in (9,19,29,49,99,199): k=int(.1*(n+1)+1e-9); print('n pos',n,'beta mean',round((n+1-k)/(n+1),3),'5-95%',beta.ppf([.05,.95],n+1-k,k).round(3),'2.5-97.5',beta.ppf([.025,.975],n+1-k,k).round(3))
pos=m[(m.seed==1)&(m.arch=='densenet121')].set_index('finding').n_eval_pos
for f,p in pos.items():
    g=np.arange(50,8000,10); pr=binom.sf(8,g,p/15000); print(f,p,'images for 95% chance of >=9 pos',g[np.argmax(pr>=.95)],'50%',g[np.argmax(pr>=.5)])
o={}
for A,a in(('DenseNet121','densenet121'),('ConvNeXtTiny','convnext_tiny')):
  for s in range(1,11):
    d=np.load(f'{sys.argv[1]}/PJR_full_rerun/predictions/{A}_seed{s:02d}_scores.npz'); Y=d['Yg_majority']; S=d['Sg'].astype(float); T=m[(m.arch==a)&(m.seed==s)].set_index('finding').loc[F].threshold.values
    L=np.array([np.sort(S[Y[:,j]==1,j])[int(.1*(Y[:,j].sum()+1)+1e-9)-1] for j in range(9)]); neg=Y.sum(1)==0; anyneg=d['Yg_any'].sum(1)==0
    for nme,th in(('NIH thr',T),('local thr',L)):
        G=S>=th; o.setdefault((a,nme),[]).append([G[neg].any(1).mean(),G[anyneg].any(1).mean(),G.sum(1).mean(),G[neg].sum(1).mean(),1-G[neg].any(1).mean()])
        ppv=[Y[G[:,j],j].mean() for j in range(9)]; o.setdefault((a,nme,'ppv'),[]).append(ppv)
    Yt=d['Yt'];G=d['St'].astype(float)>=T; n0=Yt.sum(1)==0; o.setdefault((a,'nih test neg any'),[]).append([G[n0].any(1).mean(),n0.sum()])
print(F)
for k,v in o.items(): print(k,np.mean(v,0).round(3),'min',np.min(v,0).round(3)[:1],'max',np.max(v,0).round(3)[:1])
