#!/usr/bin/env python3
"""
Summarise depth_convergence.py output against the reference depth.

Usage (from the MaiaEntropy folder):
    python depth_convergence_report.py            # uses run2026_v2

For each depth: CPL Spearman vs reference, blunder agreement and Cohen's kappa,
blunder rate, the entropy-CPL rho and entropy-blunder r with the paired
difference from the reference (cluster bootstrap by game, 2,000 iterations),
and the median time per position to complete that depth. The paper's original
depth-14 values (from the results files) are included as "paper14".
Pre-specified rule: shallowest depth with CPL rho >= 0.90, kappa >= 0.85,
and both entropy correlations within 0.01 of the reference.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

run = sys.argv[1] if len(sys.argv) > 1 else "run2026_v2"
d = pd.read_json(os.path.join(run, "depth_convergence", "positions.jsonl"), lines=True)
orig = pd.concat(pd.read_json(f, lines=True)[["game_id", "ply", "centipawn_loss"]]
                 for f in glob.glob(os.path.join(run, "results", "*.rows.jsonl")))
d = d.merge(orig.rename(columns={"centipawn_loss": "cplpaper14"}), on=["game_id", "ply"], how="left")
depths = sorted(int(c[3:]) for c in d.columns if c.startswith("cpl") and c[3:].isdigit())
ref = max(depths)
labels = [str(x) for x in depths] + ["paper14"]
col = lambda lab: "cplpaper14" if lab == "paper14" else f"cpl{lab}"

groups = list(d.groupby("game_id").indices.values())
rng = np.random.default_rng(0)
boots = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(2000)]
ent = d.entropy.to_numpy()


def rho(y, i):
    return np.corrcoef(rankdata(ent[i]), rankdata(y[i]))[0, 1]


def pbr(y, i):
    b = (y[i] > 2.0).astype(float)
    return np.corrcoef(b, ent[i])[0, 1]


yref = d[f"cpl{ref}"].to_numpy()
allidx = np.arange(len(d))
ref_rho, ref_r = rho(yref, allidx), pbr(yref, allidx)
ref_boot_rho = np.array([rho(yref, i) for i in boots])
ref_boot_r = np.array([pbr(yref, i) for i in boots])

print(f"games {d.game_id.nunique()}, moves {len(d)}, reference depth {ref}\n")
hdr = (f"{'depth':>8} {'CPL rho':>8} {'kappa':>6} {'agree%':>7} {'blund%':>7} "
       f"{'ent-CPL':>8} {'diff [95% CI]':>22} {'ent-blund':>9} {'diff [95% CI]':>22} {'med s/pos':>9}  pass")
print(hdr)
for lab in labels:
    y = d[col(lab)].to_numpy()
    ok = ~np.isnan(y)
    from scipy.stats import spearmanr
    c_rho = spearmanr(y[ok], yref[ok])[0]
    a, b = (y > 2.0), (yref > 2.0)
    po = (a == b).mean(); pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe)
    r1, r2 = rho(y, allidx), pbr(y, allidx)
    dr1 = np.array([rho(y, i) for i in boots]) - ref_boot_rho
    dr2 = np.array([pbr(y, i) for i in boots]) - ref_boot_r
    ms = d[f"ms{lab}"].median() / 1000 if lab != "paper14" else float("nan")
    passed = c_rho >= 0.90 and kappa >= 0.85 and abs(r1 - ref_rho) <= 0.01 and abs(r2 - ref_r) <= 0.01
    lo1, hi1 = np.percentile(dr1, [2.5, 97.5]); lo2, hi2 = np.percentile(dr2, [2.5, 97.5])
    print(f"{lab:>8} {c_rho:>8.3f} {kappa:>6.3f} {100*po:>7.2f} {100*pa:>7.2f} "
          f"{r1:>8.3f} {r1-ref_rho:>+7.3f} [{lo1:+.3f},{hi1:+.3f}] {r2:>9.3f} {r2-ref_r:>+7.3f} [{lo2:+.3f},{hi2:+.3f}] "
          f"{ms:>9.2f}  {'YES' if passed else ''}")
