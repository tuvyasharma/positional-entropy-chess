"""Partial Spearman correlation of entropy and CPL per cell, controlling for the five controls (Table S2).
usage: CELLS=<comma-separated cells> python partial14.py <games_dir> <rows_dir>"""
import os, sys, json, numpy as np, pandas as pd
from scipy.stats import rankdata
from clock_analysis import parse_pgn, attach_clocks
gd, rd = sys.argv[1:3]; NB=2000; rng=np.random.default_rng(1)
cells=[f[:-11] for f in sorted(os.listdir(rd)) if f.endswith('.rows.jsonl')]
def resid(y, X):
    X=np.column_stack([np.ones(len(y))]+X); b=np.linalg.lstsq(X,y,rcond=None)[0]; return y-X@b
def prep(t):
    t=t[(t.time_spent>=0)&t.clock_before.notna()].copy()
    t["abs_eval"]=t.eval_before.abs(); t["clock_frac"]=t.clock_before/t.est_time
    R=lambda s: rankdata(s)
    C=[R(t[k]) for k in ["ply","n_legal","abs_eval","self_elo","clock_frac"]]
    ex=resid(R(t.entropy),C); ey=resid(R(t.centipawn_loss),C); eb=resid(t.is_blunder.astype(float).values,C)
    return t, ex, ey, eb
def boot(t,ex,ey):
    g=list(t.groupby("game_key" if "game_key" in t else "game_id",sort=False).indices.values()); n=len(g)
    est=np.corrcoef(ex,ey)[0,1]; v=[]
    for _ in range(NB):
        i=np.concatenate([g[j] for j in rng.integers(0,n,n)]); v.append(np.corrcoef(ex[i],ey[i])[0,1])
    lo,hi=np.percentile(v,[2.5,97.5]); return [round(est,4),round(lo,4),round(hi,4)]
out={}; allt=[]
for c in cells:
    r=pd.read_json(os.path.join(rd,c+".rows.jsonl"),lines=True)
    t=attach_clocks(r,parse_pgn(os.path.join(gd,c+".pgn"))); t["game_key"]=c+t.game_id.astype(str)
    allt.append(t)
    t2,ex,ey,eb=prep(t)
    out[c]={"partial_rho":boot(t2,ex,ey),"partial_pb":boot(t2,ex,eb)}
    print(c,out[c],flush=True)
W={c:len(a) for c,a in zip(cells,allt)}
tot=sum(W.values())
out["pooled_mean"]={k:round(sum(out[c][k][0]*W[c] for c in cells)/tot,4) for k in ("partial_rho","partial_pb")}
print("pooled (move-weighted mean of cells)",out["pooled_mean"],flush=True)
json.dump(out,open(os.environ.get("OUT","partial14.json"),"w"))
