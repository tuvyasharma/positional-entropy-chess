"""Full analysis of one run: Table 1 (error), Table 2 (time), balanced-position check.

usage: python analyse_2026.py <games_dir> <results_dir> <cell> [n_boot]
Writes one JSON line of results for that cell to stdout.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clock_analysis import parse_pgn, attach_clocks  # noqa: E402

games_dir, results_dir, cell = sys.argv[1:4]
N_BOOT = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
rng = np.random.default_rng(0)


def pearson(x, y):
    return np.corrcoef(x, y)[0, 1]


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def boot(df, fn):
    """Point estimate and cluster-bootstrap 95% CI, resampling whole games."""
    groups = list(df.groupby("game_id", sort=False).indices.values())
    n = len(groups)
    cols = {c: df[c].to_numpy() for c in df.columns if c != "game_id" and df[c].dtype != object}
    est = fn(cols, np.arange(len(df)))
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([groups[i] for i in rng.integers(0, n, n)])
        vals.append(fn(cols, pick))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(est), 4), round(float(lo), 4), round(float(hi), 4)


rho_cpl = lambda c, i: spearman(c["entropy"][i], c["centipawn_loss"][i])
pb_blu = lambda c, i: pearson(c["is_blunder"][i], c["entropy"][i])
rho_time = lambda c, i: spearman(c["entropy"][i], c["time_spent"][i])

rows = pd.read_json(os.path.join(results_dir, cell + ".rows.jsonl"), lines=True)
rows["is_blunder"] = rows["is_blunder"].astype(int)
out = {"cell": cell, "games": int(rows.game_id.nunique()), "plies": len(rows),
       "blunder_rate": round(100 * rows.is_blunder.mean(), 2),
       "mean_entropy": round(rows.entropy.mean(), 3),
       "median_entropy": round(rows.entropy.median(), 3),
       "mean_cpl": round(rows.centipawn_loss.mean(), 3),
       "min_ply_per_game": int(rows.groupby("game_id").ply.max().min())}
out["rho_cpl"] = boot(rows, rho_cpl)
out["pb"] = boot(rows, pb_blu)

bal = rows[~((rows.eval_before.abs() > 2) & (rows.eval_after.abs() > 2))]
out["balanced_share"] = round(100 * len(bal) / len(rows), 1)
out["balanced_blunder_rate"] = round(100 * bal.is_blunder.mean(), 2)
out["balanced_rho_cpl"] = boot(bal[["game_id", "entropy", "centipawn_loss"]], rho_cpl)
out["balanced_pb"] = boot(bal[["game_id", "entropy", "is_blunder"]], pb_blu)
# Regan-Haworth scaled loss: each evaluation x -> sign(x) ln(1+|x|), then mover-normalised drop, clipped at 0
sc = lambda x: np.sign(x) * np.log1p(np.abs(x))
sgn = np.where(rows.ply % 2 == 0, 1.0, -1.0)
rows["scaled_loss"] = np.maximum(0.0, (sc(rows.eval_before) - sc(rows.eval_after)) * sgn)
rho_sc = lambda c, i: spearman(c["entropy"][i], c["scaled_loss"][i])
out["scaled_rho"] = boot(rows[["game_id", "entropy", "scaled_loss"]], rho_sc)
out["best_match_rate"] = round(100 * rows.best_match.mean(), 2)

games = parse_pgn(os.path.join(games_dir, cell + ".pgn"))
t = attach_clocks(rows, games)
t = t[t.time_spent >= 0]
out["time_moves"] = len(t)
out["rho_time"] = boot(t[["game_id", "entropy", "time_spent"]], rho_time)
out["median_time"] = float(t.time_spent.median())
low = t.clock_before < 0.10 * t.base_time
out["pct_low_clock"] = round(100 * low.mean(), 1)
out["blunder_rate_low_clock"] = round(100 * t[low].is_blunder.mean(), 2)
out["blunder_rate_normal_clock"] = round(100 * t[~low].is_blunder.mean(), 2)
print(json.dumps(out))
