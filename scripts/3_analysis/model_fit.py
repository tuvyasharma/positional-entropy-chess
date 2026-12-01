"""Model fit (R2, McFadden pseudo-R2) of the pooled models with entropy only, controls only and both (Table 2 caption).
usage: CELLS=<comma-separated cells> python model_fit.py   (run from a folder containing rows/ and games/)"""
import os, sys, numpy as np, pandas as pd, statsmodels.api as sm
from clock_analysis import parse_pgn, attach_clocks
cells=os.environ["CELLS"].split(","); fr=[]
for c in cells:
    r=pd.read_json(f"rows/{c}.rows.jsonl",lines=True)
    t=attach_clocks(r,parse_pgn(f"games/{c}.pgn")); t=t[(t.time_spent>=0)&t.clock_before.notna()].copy()
    t["blitz"]=int(c.startswith("blitz")); t["g"]=c+t.game_id.astype(str); fr.append(t)
t=pd.concat(fr,ignore_index=True)
t["abs_eval"]=t.eval_before.abs(); t["clock_frac"]=t.clock_before/t.est_time
Z=lambda x:(x-x.mean())/x.std()
X=pd.DataFrame({k:Z(t[k]) for k in ["entropy","ply","n_legal","abs_eval","self_elo","clock_frac"]}); X["blitz"]=t.blitz.values
y=np.log1p(t.centipawn_loss); b=t.is_blunder.astype(int)
ctrl=["ply","n_legal","abs_eval","self_elo","clock_frac","blitz"]
for name,cols in [("entropy only",["entropy"]),("controls only",ctrl),("full",["entropy"]+ctrl)]:
    Xm=sm.add_constant(X[cols]); o=sm.OLS(y,Xm).fit(); l=sm.Logit(b,Xm).fit(disp=0)
    print(f"{name:14s} R2={o.rsquared:.4f}  McFadden={l.prsquared:.4f}", flush=True)
print(len(t))
