"""Pooled regression across all cells listed in $CELLS, with a time-control indicator and no interactions (Table 2)."""
import os, sys
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clock_analysis import parse_pgn, attach_clocks
gd, rd = sys.argv[1:3]
frames = []
for c in os.environ.get("CELLS", "blitz_1300-1500,blitz_1500-1700,blitz_1700-1900,blitz_1900-2100,rapid_1300-1500,rapid_1500-1700,rapid_1700-1900,rapid_1900-2100").split(","):
        s = c.split("_")[0]
        rows = pd.read_json(os.path.join(rd, c + ".rows.jsonl"), lines=True)
        t = attach_clocks(rows, parse_pgn(os.path.join(gd, c + ".pgn")))
        t = t[(t.time_spent >= 0) & t.clock_before.notna()].copy()
        t["blitz"] = int(s == "blitz"); t["game_key"] = c + t.game_id
        frames.append(t)
t = pd.concat(frames, ignore_index=True)
t["abs_eval"] = t.eval_before.abs(); t["clock_frac"] = t.clock_before / t.est_time
Z = lambda x: (x - x.mean()) / x.std()
X = pd.DataFrame({k: Z(t[k]) for k in ["entropy", "self_elo", "ply", "n_legal", "abs_eval", "clock_frac"]})
X["blitz"] = t.blitz
g = t.game_key.astype("category").cat.codes
ols = sm.OLS(np.log1p(t.centipawn_loss), sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": g})
print(f"moves {len(t)}, games {t.game_key.nunique()}, entropy SD {t.entropy.std():.3f} bits, Elo SD {t.self_elo.std():.0f}")
print("\nOLS log(1+CPL), standardised:")
print(pd.DataFrame({"coef": ols.params, "lo": ols.conf_int()[0], "hi": ols.conf_int()[1], "p": ols.pvalues}).round(4).to_string())
print("R2", round(ols.rsquared, 4))
Xl = X.copy()
lg = sm.Logit(t.is_blunder.astype(int), sm.add_constant(Xl)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g})
ci = lg.conf_int()
print("\nLogit blunder (odds ratios per SD):")
print(pd.DataFrame({"OR": np.exp(lg.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "p": lg.pvalues}).round(4).to_string())
