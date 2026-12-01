"""
Final regression analysis (paper version).

usage: python regression_final.py <games_dir> <results_dir> [out.csv]

Per cell, on moves with valid clock data:
  A  OLS  log(1+CPL) ~ entropy                                  (R^2 only)
  B  OLS  log(1+CPL) ~ entropy + 5 controls, all standardised  (main CPL model)
  C  OLS  CPL        ~ entropy (bits) + 5 standardised controls (pawns per bit)
  D  Logit blunder   ~ entropy (bits) + 5 standardised controls (odds ratio per bit)
Controls: ply, legal moves, |evaluation before the move|, mover's Elo,
clock time remaining (share of the starting time).
Standard errors are cluster-robust by game.
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clock_analysis import parse_pgn, attach_clocks  # noqa: E402

CONTROLS = ["ply", "n_legal", "abs_eval", "self_elo", "clock_frac"]
CELLS = os.environ.get("CELLS", "blitz_1300-1500,blitz_1500-1700,blitz_1700-1900,blitz_1900-2100,rapid_1300-1500,rapid_1500-1700,rapid_1700-1900,rapid_1900-2100").split(",")
Z = lambda s: (s - s.mean()) / s.std()


def fit(y, X, groups, logit=False):
    X = sm.add_constant(X)
    kw = dict(cov_type="cluster", cov_kwds={"groups": groups})
    return sm.Logit(y, X).fit(disp=0, **kw) if logit else sm.OLS(y, X).fit(**kw)


def main(games_dir, results_dir, out_csv=None):
    out = []
    for c in CELLS:
        rows = pd.read_json(os.path.join(results_dir, c + ".rows.jsonl"), lines=True)
        t = attach_clocks(rows, parse_pgn(os.path.join(games_dir, c + ".pgn")))
        t = t[(t.time_spent >= 0) & t.clock_before.notna()].copy()
        t["abs_eval"] = t.eval_before.abs()
        t["clock_frac"] = t.clock_before / t.est_time
        g = t.game_id.astype("category").cat.codes
        ylog, ycpl, yb = np.log1p(t.centipawn_loss), t.centipawn_loss, t.is_blunder.astype(int)

        ctrl = pd.DataFrame({k: Z(t[k]) for k in CONTROLS})
        A = fit(ylog, pd.DataFrame({"entropy": Z(t.entropy)}), g)
        B = fit(ylog, ctrl.assign(entropy=Z(t.entropy)), g)
        C = fit(ycpl, ctrl.assign(entropy=t.entropy), g)
        D = fit(yb, ctrl.assign(entropy=t.entropy), g, logit=True)

        r = {"cell": c, "moves": len(t), "kept_share": len(t) / len(rows),
             "r2_entropy_only": A.rsquared, "r2_full": B.rsquared}
        lo, hi = B.conf_int().loc["entropy"]
        r.update(beta_entropy=B.params["entropy"], beta_lo=lo, beta_hi=hi)
        for k in CONTROLS:
            r["beta_" + k] = B.params[k]
        lo, hi = C.conf_int().loc["entropy"]
        r.update(pawns_per_bit=C.params["entropy"], ppb_lo=lo, ppb_hi=hi)
        lo, hi = np.exp(D.conf_int().loc["entropy"])
        r.update(or_per_bit=np.exp(D.params["entropy"]), or_lo=lo, or_hi=hi)
        out.append(r)

    df = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    if out_csv:
        df.to_csv(out_csv, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
