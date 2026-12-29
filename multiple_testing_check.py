"""Repeats the comparison with 90% sensitivity using Bonferroni-corrected bootstrap intervals (nine findings, 4,000 samples).

Usage: python multiple_testing_check.py RESULTS_DIR DenseNet121|ConvNeXtTiny
"""
import numpy as np, sys, csv, math, time
from scipy.stats import binom
R=sys.argv[1]+'/PJR_full_rerun/'; F=["Atelectasis","Cardiomegaly","Consolidation","Effusion","Infiltration","Nodule/Mass","Pleural thickening","Pneumothorax","Fibrosis"]
A=sys.argv[2]; key={'DenseNet121':'densenet121','ConvNeXtTiny':'convnext_tiny'}[A]
D=[np.load(f'{R}predictions/{A}_seed{k:02d}_scores.npz') for k in range(1,11)]
D=[{k:z[k] for k in ('Sc','St','Sg','Yc','Yt','Yg_any','Yg_majority','Yg_unanimous','Yg_single')} for z in D]
pat=np.load(R+'reports/nih_patients.npz')
ref={(r['run'],r['labels'],r['finding']):r for r in csv.DictReader(open(sys.argv[1]+'/PJR_revision_2026-12-25/results/coverage_per_run.csv')) if r['arch']==key}
rng=np.random.default_rng(2027); B=4000
def w(u,n):
    u=np.unique(u,return_inverse=True)[1]; m=u.max()+1
    return np.stack([np.bincount(rng.integers(m,size=m),minlength=m)[u] for _ in range(n)]).astype(np.float32)
wc,wt=w(pat['split1_cal'],B),w(pat['split1_test'],B); wv=w(np.arange(15000),B)
def bt(s,W):
    o=np.argsort(s);c=np.cumsum(W[:,o],1);k=np.floor(.1*(c[:,-1]+1)+1e-9);i=(c<k[:,None]).sum(1);t=s[o][np.minimum(i,len(s)-1)].astype(float);t[k<1]=-np.inf;return t
CNT={}; maxd=0;agree=0;tot=0;big=0;cov={}
for r,d in enumerate(D):
  for j,f in enumerate(F):
    pc=d['Yc'][:,j]==1; s=d['Sc'][pc,j]; t=np.sort(s)[int(.1*(len(s)+1)+1e-9)-1]; T=bt(s,wc[:,pc])
    for lab,S,Y,W in (('nih',d['St'],d['Yt'],wt),('majority',d['Sg'],d['Yg_majority'],wv)):
      p=Y[:,j]==1; c=(S[p,j]>=t).mean(); q=ref[f'split1_seed{r+1}',lab,f]
      maxd=max(maxd,abs(c-float(q['coverage'])),abs((S[~p,j]>=t).mean()-float(q['fpr'])))
      hit=S[p,j][None,:]>=T[:,None]; b=(hit*W[:,p]).sum(1)/W[:,p].sum(1); lo,hi=np.percentile(b,[2.5/9,100-2.5/9])
      v='under' if hi<.9 else 'over' if lo>.9 else 'consistent'; tot+=1; CNT[lab,v]=CNT.get((lab,v),0)+1; agree+=v==q['verdict']; big=max(big,abs(lo-float(q['lo'])),abs(hi-float(q['hi']))); cov[lab,r,j]=c
print(A,'checks by dataset and verdict:',CNT)
