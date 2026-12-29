"""Draws Figures 1 to 6 of the article from the stored results.

Usage: python make_figures.py RESULTS_DIR OUTPUT_DIR
RESULTS_DIR is the unpacked output of the experiment. It must contain PJR_full_rerun and PJR_revision_2026-12-25.
"""
import os, sys
ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
import numpy as np, pandas as pd, matplotlib as mpl, json
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'savefig.dpi':600})
B,O='#0072B2','#D55E00'; RES=ROOT+'/PJR_revision_2026-12-25/results/'
F=["Atelectasis","Cardiomegaly","Consolidation","Effusion","Infiltration","Nodule/Mass","Pleural thickening","Pneumothorax","Fibrosis"]; N=[f.replace('/Mass','/mass') for f in F]
MOD=[('densenet121','DenseNet-121'),('convnext_tiny','ConvNeXt-Tiny')]
def save(f,n):
    f.savefig(f'{OUT}/{n}.png',dpi=300,bbox_inches='tight',facecolor='w'); f.savefig(f'{OUT}/{n}.tif',dpi=600,bbox_inches='tight',facecolor='w',pil_kwargs={'compression':'tiff_lzw'}); plt.close(f)
# F1
im=np.asarray(Image.open(ROOT+'/PJR_full_rerun/reports/figure2_nih_examples.png').convert('L')); 
row=im[400]; 
xs=[(98,757),(777,1436),(1457,2116),(2136,2795)]
fig,ax=plt.subplots(1,4,figsize=(6.9,2.0))
for a,(x0,x1),t,l in zip(ax,xs,['Cardiomegaly','Effusion','Nodule/mass','Pneumothorax'],'abcd'):
    a.imshow(im[112:764,x0+5:x1-4],cmap='gray',vmin=0,vmax=255,interpolation='lanczos'); a.set_xticks([]);a.set_yticks([]); a.set_title(f'({l}) {t}',fontsize=8.5)
    for s in a.spines.values(): s.set_visible(False)
fig.subplots_adjust(wspace=.04); save(fig,'Figure_1')
from scipy.stats import beta,binom
plt.close('all'); c=pd.read_csv(RES+'coverage_per_run.csv'); c=c[c.run.str.startswith('split1')]; G='#555555'
# F2 plain black and white
fig,ax=plt.subplots(figsize=(6.9,3.7)); ax.axis('off'); ax.set_xlim(0,100.6); ax.set_ylim(0,58)
def box(x,y,w,h,t,b,shade=False):
    ax.add_patch(plt.Rectangle((x,y),w,h,fc='#ececec' if shade else 'w',ec='k',lw=.8)); ax.text(x+w/2,y+h-1.7,t,ha='center',va='top',weight='bold',fontsize=8); ax.text(x+w/2,y+h-5.3,b,ha='center',va='top',fontsize=7.4,linespacing=1.25)
def arr(*p):
    if len(p)>2: ax.plot([q[0] for q in p[:-1]],[q[1] for q in p[:-1]],color='k',lw=.8)
    ax.annotate('',p[-1],p[-2],arrowprops=dict(arrowstyle='-|>',lw=.8,color='k',shrinkA=0,shrinkB=0,mutation_scale=8))
for y,t in((48.5,'Training and\nthresholds'),(28.7,'Thresholds\napplied\nunchanged'),(8.7,'Local\nrecalibration')): ax.text(0,y,t,va='center',fontsize=8)
box(17,42,21,13,'NIH ChestX-ray14','60,005 images\n16,553 patients'); box(43,42,26,13,'20 training runs','2 models × 10 seeds\ntraining: 41,469 images\nvalidation: 6,336 images'); box(74,42,26,13,'Thresholds','calibration: 5,920 images\none per finding and run\ntarget sensitivity 90%')
arr((38,48.5),(43,48.5)); arr((69,48.5),(74,48.5))
box(17,22.2,21,13,'NIH test set','6,280 images'); box(43,22.2,26,13,'VinDr-CXR','15,000 images of adults\n3 radiologists per image\n(any, two or all three)'); box(74,22.2,26,13,'Evaluation','sensitivity\nfalse-positive rate\nvariation between runs',True)
arr((87,42),(87,35.2)); arr((69,28.7),(74,28.7)); arr((27.5,22.2),(27.5,20.2),(81,20.2),(81,22.2))
box(17,2.2,21,13,'Local samples','200 to 5,000 images\n1,000 random draws'); box(43,2.2,26,13,'Nine or more positives?','yes: set a local threshold\nno: no threshold possible'); box(74,2.2,26,13,'Evaluation','remaining\nVinDr-CXR images',True)
arr((48,22.2),(48,17.6),(27.5,17.6),(27.5,15.2)); arr((38,8.7),(43,8.7)); arr((69,8.7),(74,8.7)); save(fig,'Figure_2')
# F3 larger, simpler
npos=c[(c.arch=='densenet121')&(c.seed==1)].set_index(['labels','finding']).n_eval_pos; K=lambda mk,fc,ec,lb,ms=6:Line2D([],[],marker=mk,ls='',mfc=fc,mec=ec,ms=ms,label=lb)
CB,CA='k','#E07B00'
fig,axs=plt.subplots(1,2,figsize=(6.9,4.95),sharey=True)
def swarm(x,d=1.9,step=.115):
    o=np.argsort(x); y=np.zeros(len(x)); done=[]
    for i in o:
        for s_ in (0,1,-1,2,-2,3,-3,4,-4):
            if all(((x[i]-x[j])/d)**2+((s_*step-y[j])/step)**2>=.98 for j in done): y[i]=s_*step; break
        done.append(i)
    return y
for ax,(m,t),l in zip(axs,MOD,'ab'):
    for i,f in enumerate(F):
        if i: ax.axhline(i-.5,color='#ddd',lw=.6,zorder=0)
        q=c[(c.arch==m)&(c.labels=='nih')&(c.finding==f)].coverage*100
        ax.add_patch(plt.Rectangle((q.min(),i-.42),q.max()-q.min(),.84,fc='#cfd8df',ec='none',zorder=1))
        q=c[(c.arch==m)&(c.labels=='majority')&(c.finding==f)]; x=q.coverage.values*100
        ax.scatter(x,i+swarm(x),s=23,c=[{'under':CB,'over':CA}.get(v,'w') for v in q.verdict],edgecolors='k',lw=.7,zorder=3,clip_on=False)
    ax.axvline(90,color='k',ls='--',lw=.9,zorder=2); ax.set_title(f'({l}) {t}',loc='left',fontsize=10); ax.set_xlabel('Sensitivity (%)',fontsize=9); ax.set_xlim(38,101); ax.set_xticks(range(40,101,10)); ax.tick_params(labelsize=8.5)
axs[0].set_yticks(range(9),N,fontsize=9); axs[0].set_ylim(8.5,-.5); axs[1].tick_params(left=False)
fig.legend(handles=[K('o',CB,'k','below target'),K('o','w','k','consistent with target'),K('o',CA,'k','above target'),mpl.patches.Patch(fc='#cfd8df',label='range of ten runs, NIH test')],loc='lower center',ncol=4,frameon=False,fontsize=8.5,handletextpad=.4,columnspacing=1.4)
fig.tight_layout(rect=(0,.045,1,1),w_pad=1.5); save(fig,'Figure_3')
# F4 operating points
fig,axs=plt.subplots(1,2,figsize=(6.9,3.9),sharey=True)
OFF={'densenet121':{'Atelectasis':(32,54.2,'left'),'Cardiomegaly':(49,93.6,'left'),'Consolidation':(36,98.4,'right'),'Effusion':(21,87.8,'left'),'Infiltration':(76,92.3,'left'),'Nodule/Mass':(48.5,86.6,'left'),'Pleural thickening':(77,100.6,'center'),'Pneumothorax':(47,98.2,'left'),'Fibrosis':(83,94.6,'left')},
'convnext_tiny':{'Atelectasis':(30,71.3,'left'),'Cardiomegaly':(38,85.2,'right'),'Consolidation':(29.5,101.2,'left'),'Effusion':(13.5,88.2,'center'),'Infiltration':(82,98.5,'left'),'Nodule/Mass':(48,97.6,'left'),'Pleural thickening':(68,101.3,'center'),'Pneumothorax':(23,96.7,'center'),'Fibrosis':(81,94.2,'left')}}
for ax,(m,t),l in zip(axs,MOD,'ab'):
    ax.axhline(90,color='k',ls='--',lw=.8)
    for f,n in zip(F,N):
        a,b=[c[(c.arch==m)&(c.labels==lab)&(c.finding==f)][['fpr','coverage']].mean().values*100 for lab in('nih','majority')]
        ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',color='#999',lw=.9,shrinkA=2,shrinkB=3)); ax.scatter(*a,s=16,marker='s',fc='w',ec=B,lw=.9,zorder=3); ax.scatter(*b,s=22,color=O,zorder=4)
        x,y,h=OFF[m][f]; ax.text(x,y,n,fontsize=6.8,va='center',ha=h,zorder=2.5,bbox=dict(fc='w',ec='none',pad=.4,alpha=.85))
        if (m,f) in(('convnext_tiny','Cardiomegaly'),('convnext_tiny','Fibrosis')): ax.plot([b[0],x-(1 if h=='left' else 3)],[b[1],y+(0 if h=='left' else 1.2)],color='#bbb',lw=.5,zorder=1)
    ax.set_xlim(4,101); ax.set_ylim(50,103); ax.set_xlabel('False-positive rate (%)'); ax.set_title(f'({l}) {t}',loc='left',fontsize=9)
axs[0].set_ylabel('Sensitivity (%)'); axs[1].tick_params(left=False); fig.legend(handles=[K('s','w',B,'NIH test'),K('o',O,O,'VinDr-CXR, same threshold')],loc='lower center',ncol=2,frameon=False,fontsize=7.5); fig.tight_layout(rect=(0,.05,1,1)); save(fig,'Figure_4')
# F5 slope small multiples
fig,axs=plt.subplots(2,5,figsize=(6.9,3.6),sharex=True,sharey=True); LB=['any','majority','unanimous']; A=axs.ravel()
for k,(f,n) in enumerate(zip(F,N)):
    ax=A[k]; ax.axhline(90,color='k',ls='--',lw=.7)
    for (m,t),col,dx in zip(MOD,('#0072B2','#CC5A9E'),(-.05,.05)):
        v=np.array([c[(c.arch==m)&(c.labels==z)&(c.finding==f)].sort_values('seed').coverage.values*100 for z in LB]); x=np.arange(3)+dx
        ax.fill_between(x,v.min(1),v.max(1),color=col,alpha=.18,lw=0); ax.plot(x,v.mean(1),color=col,marker='o',ms=3.5,lw=1.3)
    ax.set_title(n,fontsize=8); ax.set_xticks(range(3),['any','≥ 2','all 3']); ax.set_ylim(30,103); ax.set_xlim(-.25,2.25); ax.tick_params(labelsize=7,labelbottom=True)
A[9].axis('off'); A[9].legend(handles=[Line2D([],[],color=k,marker='o',ms=3.5,lw=1.3,label=t) for (_,t),k in zip(MOD,('#0072B2','#CC5A9E'))]+[mpl.patches.Patch(color='#999',alpha=.35,label='lowest to highest\nof ten runs'),Line2D([],[],color='k',ls='--',lw=.7,label='90% target')],frameon=False,fontsize=7,loc='center')
fig.supylabel('Sensitivity on VinDr-CXR (%)',fontsize=8,x=.01); fig.supxlabel('Readers who must mark the finding',fontsize=8,y=.01); fig.tight_layout(pad=.6); save(fig,'Figure_5')
# F6
fig,axs=plt.subplots(1,2,figsize=(6.9,3.3),gridspec_kw=dict(width_ratios=[1.25,1],wspace=.8)); ax=axs[0]; g=np.unique(np.round(np.logspace(2,np.log10(6000),250)).astype(int))
L=pd.read_csv(RES+'local_recalibration.csv'); L=L[L.arch=='densenet121']; order=sorted(F,key=lambda f:-npos['majority',f]); cm=plt.cm.viridis(np.linspace(0,.88,9))
for f,k in zip(order,cm):
    ax.plot(g,binom.sf(8,g,npos['majority',f]/15000)*100,color=k,lw=1.3); q=L[L.finding==f]; ax.scatter(q.n_local,100*(1-q.share_no_threshold),s=11,color=k,zorder=3)
ax.set_xscale('log'); ax.set_xticks([100,200,500,1000,2000,5000],['100','200','500','1,000','2,000','5,000']); ax.minorticks_off(); ax.set_xlabel('Local images drawn at random'); ax.set_ylabel('Samples that allow a threshold (%)'); ax.set_title('(a) Is a local threshold possible?',loc='left',fontsize=9)
ax.legend(handles=[Line2D([],[],color=k,lw=1.6,label=f"{f.replace('/Mass','/mass')} ({100*npos['majority',f]/15000:.1f}%)") for f,k in zip(order,cm)],fontsize=6.3,frameon=False,loc='center left',bbox_to_anchor=(.98,.5),handlelength=1.2)
ax=axs[1]; p=ax.get_position(); ax.set_position([p.x0+.03,p.y0,p.width,p.height]); n=np.arange(9,301); k=np.floor(.1*(n+1)+1e-9); n2=n[(n+1)%10==0]; k2=(n2+1)//10
ax.fill_between(n2,beta.ppf(.05,n2+1-k2,k2)*100,beta.ppf(.95,n2+1-k2,k2)*100,color='#009E73',alpha=.25,lw=0); ax.plot(n2,[90]*len(n2),color='#009E73',lw=1.5); ax.set_xlabel('Positive images used'); ax.set_ylabel('Sensitivity on later images (%)'); ax.set_ylim(65,101); ax.set_xlim(0,300); ax.set_title('(b) How precise is it?',loc='left',fontsize=9); ax.text(150,91.2,'average',fontsize=7,ha='center',color='#00664b'); ax.text(150,79.5,'range containing 90%\nof local samples',fontsize=7,ha='center',color='#00664b')
save(fig,'Figure_6')
