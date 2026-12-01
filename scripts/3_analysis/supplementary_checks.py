#!/usr/bin/env python3
"""Supplementary results: Table S6 (Maia-3 vs Stockfish-derived entropy in pooled regressions),
Table S7 (blunder rate and mean CPL by entropy bin) and the robustness checks reported in Section 3.

usage: python supplementary_checks.py <games_dir> <rows_dir> <engine_moves.csv.gz> [n_boot]
  games_dir           folder of <cell>.pgn files (for clock data)
  rows_dir            folder of <cell>.rows.jsonl files (per-move Maia-3 entropy and Stockfish results)
  engine_moves.csv.gz per-move Stockfish-derived entropy on the engine subsample (data/engine_subsample)
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clock_analysis import parse_pgn, attach_clocks  # noqa: E402

CELLS = [f"{tc}_{lo}-{lo + 200}" for tc in ("blitz", "rapid") for lo in range(1100, 2500, 200)]
games_dir, rows_dir, eng_path = sys.argv[1:4]
N_BOOT = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
rng = np.random.default_rng(0)
Z = lambda s: (s - s.mean()) / s.std()
spearman = lambda x, y: np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def load():
    """All analysed moves (rows) and, separately, the moves with clock data attached."""
    rows, clocked = [], []
    for c in CELLS:
        r = pd.read_json(os.path.join(rows_dir, c + ".rows.jsonl"), lines=True).assign(cell=c)
        rows.append(r)
        clocked.append(attach_clocks(r, parse_pgn(os.path.join(games_dir, c + ".pgn"))))
    return pd.concat(rows, ignore_index=True), pd.concat(clocked, ignore_index=True)


def fit(y, X, groups, logit=False):
    X = sm.add_constant(X)
    kw = dict(cov_type="cluster", cov_kwds={"groups": groups})
    return sm.Logit(y, X).fit(disp=0, **kw) if logit else sm.OLS(y, X).fit(**kw)


def table_s6(df):
    e = pd.read_csv(eng_path)[["cell", "game_id", "ply", "sf_entropy"]]
    t = df.merge(e, on=["cell", "game_id", "ply"])
    t = t[(t.time_spent >= 0) & t.clock_before.notna()].copy()
    t["abs_eval"] = t.eval_before.abs()
    t["clock_frac"] = t.clock_before / t.est_time
    t["blitz"] = t.cell.str.startswith("blitz").astype(float)
    g = t.game_id.astype("category").cat.codes
    ctrl = pd.DataFrame({k: Z(t[k]) for k in ["ply", "n_legal", "abs_eval", "self_elo", "clock_frac"]}).assign(blitz=t.blitz)
    ylog, yb = np.log1p(t.centipawn_loss), t.is_blunder.astype(int)
    print(f"\nTable S6: engine subsample, {t.game_id.nunique()} games, {len(t)} moves with valid clock data")
    for name, preds in [("Maia-3 only", ["entropy"]), ("Stockfish only", ["sf_entropy"]), ("Both", ["entropy", "sf_entropy"])]:
        X = ctrl.assign(**{p: Z(t[p]) for p in preds})
        a, b = fit(ylog, X, g), fit(yb, X, g, logit=True)
        for p in preds:
            ci, oci = a.conf_int().loc[p], np.exp(b.conf_int().loc[p])
            print(f"  {name:15s} {p:11s} beta {a.params[p]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  "
                  f"OR {np.exp(b.params[p]):.2f} [{oci[0]:.2f}, {oci[1]:.2f}]  R2 {a.rsquared:.3f}  pseudo-R2 {b.prsquared:.3f}")
    per_cell = t.groupby("cell").apply(lambda x: spearman(x.entropy, x.sf_entropy))
    print(f"  Spearman rho between the two entropies: mean of per-cell values {per_cell.mean():.2f} "
          f"(range {per_cell.min():.2f} to {per_cell.max():.2f}); pooled {spearman(t.entropy, t.sf_entropy):.2f}")


def table_s7(df):
    edges = [0, .5, 1, 1.5, 2, 2.5, 3, 3.5, np.inf]
    labels = ["0.0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", ">=3.5"]
    b = pd.cut(df.entropy, edges, right=False, labels=labels)
    codes = b.cat.codes.to_numpy()
    bl = df.is_blunder.to_numpy(float)
    groups = list(df.groupby("game_id", sort=False).indices.values())
    boot = []
    for _ in range(N_BOOT):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        k, v = codes[pick], bl[pick]
        boot.append(np.bincount(k, v, 8) / np.bincount(k, minlength=8))
    lo, hi = np.percentile(np.array(boot) * 100, [2.5, 97.5], axis=0)
    print(f"\nTable S7: {len(df)} moves, cluster bootstrap {N_BOOT} iterations")
    for i, lab in enumerate(labels):
        m = codes == i
        print(f"  {lab:8s} moves {m.sum():7d}  share {100 * m.mean():4.1f}%  blunder {100 * bl[m].mean():5.2f} "
              f"[{lo[i]:.2f}, {hi[i]:.2f}]  mean CPL {df.centipawn_loss[m].mean():.2f}")


def robustness(df):
    print("\nRobustness checks (range across the 14 cells)")
    res = {"single legal move excluded": [], "entropy > 0.5 bits (rho)": [], "entropy > 0.5 bits (r)": [],
           "decided-position check, signed (rho)": []}
    n_single = (df.n_legal == 1).sum()
    for c, t in df.groupby("cell"):
        s = t[t.n_legal > 1]
        res["single legal move excluded"].append(spearman(s.entropy, s.centipawn_loss))
        h = t[t.entropy > 0.5]
        res["entropy > 0.5 bits (rho)"].append(spearman(h.entropy, h.centipawn_loss))
        res["entropy > 0.5 bits (r)"].append(np.corrcoef(h.is_blunder, h.entropy)[0, 1])
        # a move is 'decided' only if the mover's evaluation stays beyond 2 pawns on the same side,
        # so moves that throw away a winning position (e.g. +3 to -3) count as balanced
        sign = np.where(t.ply % 2 == 0, 1, -1)
        before, after = t.eval_before * sign, t.eval_after * sign
        decided = ((before > 2) & (after > 2)) | ((before < -2) & (after < -2))
        b = t[~decided]
        res["decided-position check, signed (rho)"].append(spearman(b.entropy, b.centipawn_loss))
    print(f"  moves with a single legal move: {n_single} ({100 * n_single / len(df):.1f}%)")
    for k, v in res.items():
        print(f"  {k}: {min(v):.3f} to {max(v):.3f}")


if __name__ == "__main__":
    df, clocked = load()
    table_s7(df)
    robustness(df)
    table_s6(clocked)
