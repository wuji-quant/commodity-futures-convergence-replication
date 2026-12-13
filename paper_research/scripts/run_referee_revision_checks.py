"""Re-run reviewer-requested threshold diagnostics with circular block-period resampling.

All outputs are new files under outputs/referee_revision. The panel rows are
fixed; each bootstrap replication draws a circular sequence of calendar periods
in blocks and maps donor residuals by commodity onto each recipient period's
active commodity set (preserving the unbalanced observation mask).
"""
from __future__ import annotations
import itertools, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(HERE))
from run_noarb_boundary_task1 import CONTROLS,HORIZONS_4H,build_analysis_panels,sync_samples
from run_noarb_boundary_task1b import masked_sample
from paper_research.src.noarb_boundary import (LR_CV_95,build_fe_control_matrix,threshold_grid,
 threshold_search_single,lr_confidence_interval,varying_regressor,_mode_keep)

OUT=ROOT/'paper_research'/'outputs'/'referee_revision'; OUT.mkdir(parents=True,exist_ok=True)
B=int(os.environ.get('REVISION_NBOOT','1000')); SEED=20261212
FILTERS=('CLV','VFR','OI','Holiday')

def adjust_p(p):
    p=np.asarray(p,float); n=len(p); order=np.argsort(p); ranked=p[order]
    holm=np.maximum.accumulate((n-np.arange(n))*ranked); holm=np.minimum(holm,1.)
    inv=np.empty(n,int); inv[order]=np.arange(n); holm=holm[inv]
    bh=np.minimum.accumulate((ranked*n/np.arange(1,n+1))[::-1])[::-1]; bh=np.minimum(bh,1.)
    out=np.empty(n); out[order]=bh
    return holm,out

def cbb(y,M,q,taus,period,entity,calendar,L,seed,nboot=B,chunk=20):
    """Fixed-regressor null bootstrap; contiguous period blocks, circular wrap."""
    y=np.asarray(y,float); M=np.asarray(M,float); q=np.asarray(q,float)
    tids=np.asarray(calendar); ents=np.unique(entity); tpos={x:i for i,x in enumerate(tids)}; epos={x:i for i,x in enumerate(ents)}
    ti=np.array([tpos[x] for x in period]); ei=np.array([epos[x] for x in entity]); T=len(tids); n=len(y)
    inv=np.linalg.pinv(M.T@M); r0=y-M@(inv@(M.T@y));
    # Null model has fixed effects and controls but no threshold term.
    resid=np.full((T,len(ents)),np.nan); resid[ti,ei]=r0
    V=varying_regressor(q,taus,'level'); keep=_mode_keep(q,taus,'level',.05)
    G=V-M@(inv@(M.T@V)); den=np.einsum('ij,ij->j',G,G); usable=keep&(den>1e-12); den=np.maximum(den,1e-12)
    dof=max(n-M.shape[1]-1,1)
    ssr0=float(r0@r0); num=G.T@r0; obs_ssr=np.where(usable,ssr0-num*num/den,np.inf)
    obsF=(ssr0-float(np.min(obs_ssr)))/max(float(np.min(obs_ssr))/dof,1e-30)
    # active recipient row slots and donor rows with matching entities
    active=[np.flatnonzero(ti==t) for t in range(T)]
    rng=np.random.default_rng(seed); fb=np.empty(nboot); done=0
    while done<nboot:
      m=min(chunk,nboot-done); starts=rng.integers(0,T,size=(m,math.ceil(T/L)))
      src=np.concatenate([(starts[:,:,None]+np.arange(L))%T],axis=2).reshape(m,-1)[:,:T]
      est=np.zeros((m,n))
      # Matching-entity residual mapping. If the donor period misses an entity,
      # map to its nearest observed period on the circular calendar.
      for t,rows in enumerate(active):
        for row in rows:
          e=ei[row]
          d=src[:,t]; miss=~np.isfinite(resid[d,e])
          if miss.any():
            d=d.copy(); obs=np.flatnonzero(np.isfinite(resid[:,e]))
            for ix in np.flatnonzero(miss):
              dist=np.minimum((obs-d[ix])%T,(d[ix]-obs)%T); d[ix]=obs[np.argmin(dist)]
          est[:,row]=resid[d,e]
      rs=est-(est@M@inv.T)@M.T; rss=np.einsum('ij,ij->i',rs,rs); score=rs@G
      ss=np.where(usable[None,:],rss[:,None]-score**2/den[None,:],np.inf).min(axis=1)
      fb[done:done+m]=(rss-ss)/np.maximum(ss/dof,1e-30); done+=m
    return {'obsF':obsF,'p':(1+np.sum(fb>=obsF))/(nboot+1),'boot':fb}

def main():
  p=build_analysis_panels(); frame=p['4H']; info=sync_samples(frame,'4H')['s046']; base=frame[info['mask'] & frame['bin'].ge(0)].dropna(subset=CONTROLS['4H']+['dir_h8','confirm','gate_admissible']).copy()
  # Maintain each subset's own unbalanced mask, sorted on the shared calendar.
  records=[]; boot_by_spec=[]; calendar=np.sort(base['time_idx'].unique())
  for bits in itertools.product((0,1),repeat=4):
    key=''.join(str(x) for x in bits); sub=base.copy();
    # Confirmation (candle + CLV) is treated as the first filter family.
    if bits[0]: sub=sub[sub.confirm]
    if bits[1]: sub=sub[sub.vol_ok]
    if bits[2]: sub=sub[sub.oi_ok]
    if bits[3]: sub=sub[~sub.pre_holiday]
    sub=sub.sort_values(['time_idx','product']).reset_index(drop=True)
    M,_=build_fe_control_matrix(sub,control_cols=CONTROLS['4H']); q=sub.q.to_numpy(); y=sub.dir_h8.to_numpy(); taus=threshold_grid(q,trim=.05)
    sr=threshold_search_single(y,M,q,taus,mode='level',min_share=.05); ci=lr_confidence_interval(sr['lr'],taus,sr['idx_hat'],cv=LR_CV_95)
    tperiods=sub.time_idx.nunique(); L=max(8,int(math.floor(4*(tperiods/100)**(2/9))))
    b8=cbb(y,M,q,taus,sub['time_idx'].to_numpy(),sub['product'].to_numpy(),calendar,8,SEED,B)
    b12=cbb(y,M,q,taus,sub['time_idx'].to_numpy(),sub['product'].to_numpy(),calendar,12,SEED+100,B)
    records.append(dict(mask=key,filters=';'.join(f for f,on in zip(FILTERS,bits) if on) or 'none',N=len(sub),T=tperiods,L_DK=L,tau=sr['tau_hat'],lr_lo=ci['lo'],lr_hi=ci['hi'],supF=sr['f_stat'],p_L8=b8['p'],p_L12=b12['p'],delta_BIC=sr['bic1']-sr['bic0']))
    boot_by_spec.append(b8['boot'])
  tab=pd.DataFrame(records)
  # Common seed and calendar yield a shared bootstrap block-start trajectory.
  tab['p_holm'],tab['q_BH']=adjust_p(tab.p_L8)
  observed=tab.supF.to_numpy(); nboot=min(map(len,boot_by_spec)); null=np.vstack([x[:nboot] for x in boot_by_spec]).T
  maxnull=np.nanmax(null,axis=1); maxobs=float(np.max(observed)); pmax=(1+np.sum(maxnull>=maxobs))/(nboot+1)
  tab['p_maxsup_FWER']=pmax
  tab.to_csv(OUT/'filter_grid_thresholds.csv',index=False)
  pd.DataFrame({'rep':np.arange(nboot),'max_supF_null':maxnull}).to_csv(OUT/'max_supF_null.csv',index=False)
  (OUT/'joint_summary.txt').write_text(f'B={B}; Max observed sup-F={maxobs:.8g}; Max-sup-F joint bootstrap FWER p={pmax:.8g}; bootstrap block lengths L=8,12; DK bandwidth L=max(h,floor(4(T/100)^(2/9))).\n',encoding='utf-8')
  print(tab.to_string(index=False)); print((OUT/'joint_summary.txt').read_text())
if __name__=='__main__': main()
