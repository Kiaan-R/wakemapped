# Evaluation code for the Wake Mapped road-design score (run Nov 22, 2026).
# Note: the "Top 10% capture" figures this script prints for baselines with many tied scores (speed limit,
# road class, past-crash counts) use one arbitrary tie-break. The site and wake-mapped-metrics.json use the
# average over 200 random tie-breaks instead, which gives 22% (not 28%) for road class and 47% (not 50%)
# for past crashes on the segment. ROC-AUC values are unaffected by ties.
"""County-wide evaluation of a lean structural pedestrian/bike crash screening model.
Data: Wake street centerlines (74k segments), NCDOT ped/bike crashes (6.5k), intersections (36k pts).
Plain-language steps are in comments."""
import json, numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
D=''  # folder holding wake_crashes.json, wake_streets.json, wake_intersections.json
c=pd.DataFrame(json.load(open(D+'wake_crashes.json')))
s=pd.DataFrame(json.load(open(D+'wake_streets.json')))
ix=np.array(json.load(open(D+'wake_intersections.json')))
s=s[s.length_m>0].reset_index(drop=True)
LAT0=35.8
def xy(lat,lon): return np.c_[(lon+78.6)*111320*np.cos(np.radians(LAT0)),(lat-LAT0)*110540]
M=xy(s.lat.values,s.lon.values);P0=xy(s.lat0.values,s.lon0.values);P1=xy(s.lat1.values,s.lon1.values)
C=xy(c.lat.values,c.lon.values)
# 1. match each crash to nearest street (distance to a 2-piece line through start, middle, end)
def pseg(p,a,b):
    ab=b-a;t=np.clip(((p-a)*ab).sum(1)/np.maximum((ab**2).sum(1),1e-9),0,1)
    return np.linalg.norm(p-(a+ab*t[:,None]),axis=1)
tree=cKDTree(M);K=20
d,idx=tree.query(C,k=K)
best=np.full(len(c),-1);bd=np.full(len(c),1e9)
for j in range(K):
    i=idx[:,j];dd=np.minimum(pseg(C,P0[i],M[i]),pseg(C,M[i],P1[i]))
    m=dd<bd;bd[m]=dd[m];best[m]=i[m]
ok=bd<=40
print('crashes matched within 40m: %d of %d (%.0f%%)'%(ok.sum(),len(c),100*ok.mean()))
c['seg']=np.where(ok,best,-1);cm=c[c.seg>=0]
# 2. structural features only (no crash history)
cls=pd.get_dummies(s.CLASSNAME,prefix='c').astype(int)
it=cKDTree(xy(ix[:,0],ix[:,1]))
s['int150']=[len(x) for x in it.query_ball_point(M,150)]
s['street_dens']=[len(x) for x in tree.query_ball_point(M,300)]
s['speed']=s.SPEED.fillna(25);s['oneway']=(s.ONE_WAY!='BI').astype(int);s['state']=(s.STATEROAD>0).astype(int)
s['len']=s.length_m.clip(upper=1000)
X=pd.concat([s[['speed','oneway','state','len','int150','street_dens']],cls],axis=1)
s['y_any']=s.index.isin(cm.seg).astype(int)
print('segments %d, with crash %d (%.1f%%)'%(len(s),s.y_any.sum(),100*s.y_any.mean()))
rng=np.random.default_rng(0)
def boot(y,sc,ref=None,n=500):
    a=[];idx_=np.arange(len(y))
    for _ in range(n):
        b=rng.choice(idx_,len(y));
        if y[b].sum()==0:continue
        a.append(roc_auc_score(y[b],sc[b])-(roc_auc_score(y[b],ref[b]) if ref is not None else 0))
    return np.percentile(a,[2.5,97.5])
def auc_ci(y,sc,ref=None):
    return roc_auc_score(y,sc),boot(y,sc,ref)
def abs_ci(y,sc,n=300):
    bs=[]
    for _ in range(n):
        b=rng.choice(len(y),len(y));bs.append(roc_auc_score(y[b],sc[b]))
    return np.percentile(bs,[2.5,97.5])
def topk(y,sc,k=.1):
    n=int(len(y)*k);o=np.argsort(-sc)[:n];return y[o].sum()/y.sum()
def mkrf(): return RandomForestClassifier(n_estimators=200,min_samples_leaf=20,max_features='sqrt',max_depth=10,class_weight='balanced',n_jobs=-1,random_state=0)
def mklr(): return make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000))
def oof(model,Xm,y,folds=5):
    out=np.zeros(len(y));cv=StratifiedKFold(folds,shuffle=True,random_state=0)
    for tr,te in cv.split(Xm,y):
        m=model();m.fit(Xm.iloc[tr],y[tr]);out[te]=m.predict_proba(Xm.iloc[te])[:,1]
    return out
res=[];out=open(D+'evaluation-results.md','w')
def W(t):print(t);out.write(t+'\n')
W('# Wake County-wide evaluation (generated %s)\n'%pd.Timestamp.now().date())
W('%d street segments, %d ped/bike crashes (%d matched within 40 m). Structural features only: road class, speed limit, one-way, state road, length, intersection count within 150 m, street density within 300 m.\n'%(len(s),len(c),len(cm)))
# ---- Test 1: temporal ----
for cut in (2021,2022):
    early=cm[cm.CrashYear<=cut];late=cm[cm.CrashYear>cut]
    ye=s.index.isin(early.seg).astype(int);yl=s.index.isin(late.seg).astype(int)
    # past-crash baseline + class-rate baseline (class rate from early labels, out-of-fold not needed: 1 number per class)
    past=np.bincount(early.seg,minlength=len(s)).astype(float)
    rate=s.groupby('CLASSNAME').apply(lambda g:ye[g.index].mean(),include_groups=False);crate=s.CLASSNAME.map(rate).values
    sp=s.speed.values.astype(float)
    # local density from early crashes within 300m excluding own segment
    ct=cKDTree(xy(early.lat.values,early.lon.values))
    nb=np.array([len(x) for x in ct.query_ball_point(M,300)])-past
    rf=oof(mkrf,X,ye);lr=oof(mklr,X,ye)
    Xh=X.copy();Xh['past']=past;Xh['near']=nb
    rfh=oof(mkrf,Xh,ye)
    W('## Temporal holdout: labels through %d, test %d to 2025 (%d segments with a new crash)\n'%(cut,cut+1,yl.sum()))
    W('| Model | ROC-AUC all segments (95% CI) | Top 10% capture | AUC on segments with NO prior crash |');W('|---|---|---|---|')
    nop=ye==0
    for name,sc in [('Random Forest, structural only',rf),('Logistic regression, structural only',lr),('Random Forest + crash history',rfh),('Baseline: road-class crash rate',crate),('Baseline: speed limit',sp),('Baseline: past crashes on segment',past),('Baseline: past crashes within 300 m (incl. segment)',nb+past)]:
        a,ci=auc_ci(yl,sc);a2=roc_auc_score(yl[nop],sc[nop]) if len(set(sc[nop]))>1 else float('nan')
        W('| %s | %.3f (%.3f to %.3f) | %.0f%% | %.3f |'%(name,a,*abs_ci(yl,sc),100*topk(yl,sc),a2))
    for nm,sc in [('RF structural',rf),('RF + history',rfh)]:
        for bn,bs in [('class-rate',crate),('past crashes',past),('crashes within 300 m',nb+past)]:
            lo,hi=boot(yl,sc,bs,300);W('- AUC difference, %s minus %s baseline: %.3f to %.3f (95%% CI)'%(nm,bn,lo,hi))
    W('')
# ---- Test 2: leave one municipality out ----
W('## Leave-one-municipality-out (static label: any crash ever; train on all other municipalities)\n')
W('| Held-out (CORP code) | Segments | With crash | RF AUC | LR AUC | Road-class baseline AUC |');W('|---|---|---|---|---|---|')
yv=s.y_any.values;big=s.CORP.value_counts();tot=[]
for code in [k for k,v in big.items() if v>=1000 and s[s.CORP==k].y_any.sum()>=30]:
    te=(s.CORP==code).values;tr=~te
    rf=mkrf().fit(X[tr],yv[tr]);lr=mklr().fit(X[tr],yv[tr])
    r=pd.Series(yv[tr]).groupby(s.CLASSNAME[tr].values).mean();cr=s.CLASSNAME[te].map(r).fillna(yv[tr].mean()).values
    a1=roc_auc_score(yv[te],rf.predict_proba(X[te])[:,1]);a2=roc_auc_score(yv[te],lr.predict_proba(X[te])[:,1]);a3=roc_auc_score(yv[te],cr)
    W('| %s | %d | %d | %.3f | %.3f | %.3f |'%(code,te.sum(),yv[te].sum(),a1,a2,a3))
W('\nCORP codes: RA Raleigh, WC unincorporated Wake, CA Cary, AP Apex, WF Wake Forest, FV Fuquay-Varina, HS Holly Springs, GR Garner, KD Knightdale, MV Morrisville, RO Rolesville.')
out.close()
