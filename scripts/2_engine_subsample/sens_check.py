"""Sensitivity check for the engine comparison (balanced positions; tau fitted on balanced positions only).
usage: python sens_check.py <cell> [cell...]   (run from a folder containing engine_compare.py, mpv_merged/ and ../rows/)"""
import json,os,sys,numpy as np,pandas as pd
from scipy.stats import rankdata
src=open('engine_compare.py').read()
ns={"__file__":os.path.abspath("engine_compare.py")}; exec(src.split("mpv_dir, rows_dir")[0],ns)  # imports
exec("\n".join([src[src.index("def prep"):src.index("def spearman")]]),ns)
sp=lambda x,y: np.corrcoef(rankdata(x),rankdata(y))[0,1]
for c in sys.argv[1:]:
    m=pd.read_json(f'mpv_merged/{c}.jsonl',lines=True).drop_duplicates(["game_id","ply"])
    r=pd.read_json(f'../rows/{c}.rows.jsonl',lines=True)
    m=m[["game_id","ply","topk","eval_after"]].merge(r[["game_id","ply","entropy","centipawn_loss","is_blunder","eval_before","n_legal"]],on=["game_id","ply"]).reset_index(drop=True)
    G,gp,it=ns['prep'](m); tau=ns['fit_tau'](G,gp,it); s=ns['entropy'](G,tau)
    for lab,mask in [("all",np.ones(len(m),bool)),("|eval|<=2",m.eval_before.abs().values<=2),("|eval|<=2 & legal>=20",(m.eval_before.abs().values<=2)&(m.n_legal.values>=20))]:
        e,y,b,ss=m.entropy.values[mask],m.centipawn_loss.values[mask],m.is_blunder.values[mask].astype(float),s[mask]
        print(c,lab,mask.sum(),'tau',round(tau,2),'rho M',round(sp(e,y),3),'rho SF',round(sp(ss,y),3),'r M',round(np.corrcoef(b,e)[0,1],3),'r SF',round(np.corrcoef(b,ss)[0,1],3), 'meanSF',round(ss.mean(),2))
    # tau fitted on balanced only
    msk=m.eval_before.abs().values<=2; t2=ns['fit_tau'](G[msk],gp[msk],it[msk]); s2=ns['entropy'](G[msk],t2)
    print(c,'balanced-fitted tau',round(t2,2),'rho SF',round(sp(s2,m.centipawn_loss.values[msk]),3),'r SF',round(np.corrcoef(m.is_blunder.values[msk].astype(float),s2)[0,1],3))
