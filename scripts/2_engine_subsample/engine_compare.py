#!/usr/bin/env python3
"""
Engine comparison (H3): Maia-3 entropy vs Stockfish-derived entropy on the MultiPV-20 subset.

usage: engine_compare.py <mpv_dir> <rows_dir> <games_dir> <out_prefix> [n_boot]
  mpv_dir   rescore/depth18_mpv20_subset (one <cell>.jsonl per cell; 'topk' = top-20 evals, mover POV, pawns)
  rows_dir  merged depth-18 rows (Maia entropy + depth-18 CPL/blunders from the full re-score)

Softmax: w_i = exp(-(E_best - E_i)/tau), p_i = w_i / sum_j w_j.
tau fitted per cell by maximum likelihood of the played move (played move added as an extra option
when it is outside the top 20; its value = best - CPL from the same MultiPV record).
Two-fold cross-fitting: games split at random in halves; each half's entropy uses the other half's tau.
Stockfish-derived entropy itself is computed from the top-20 moves only (a property of the position).
"""
import json, os, sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "3_analysis"))
from clock_analysis import parse_pgn, attach_clocks

mpv_dir, rows_dir, games_dir, outp = sys.argv[1:5]
NB = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
rng = np.random.default_rng(2026)

def prep(m):
    """arrays: gaps (n, K) = E_best - E_i for top-K (nan-padded), played gap, in_top flag."""
    K = max(len(t) for t in m.topk)
    G = np.full((len(m), K), np.nan)
    for i, t in enumerate(m.topk):
        t = np.asarray(t, float); G[i, :len(t)] = t[0] - t
    best = np.array([t[0] for t in m.topk])
    # value of the played move from the same record: eval_after in mover POV
    sign = np.where(m.ply.values % 2 == 0, 1.0, -1.0)
    v_played = np.clip(m.eval_after.values, -10, 10) * sign
    g_played = np.maximum(0.0, best - v_played)
    worst = np.nanmax(G, axis=1)
    in_top = g_played <= worst + 1e-9
    return G, g_played, in_top

def negll(tau, G, gp, intop):
    W = np.exp(-G / tau); Z = np.nansum(W, axis=1)
    Z = Z + np.where(intop, 0.0, np.exp(-gp / tau))
    return -np.sum(-gp / tau - np.log(Z))

def fit_tau(G, gp, intop):
    r = minimize_scalar(negll, bounds=(0.02, 10.0), args=(G, gp, intop), method="bounded",
                        options={"xatol": 1e-4})
    return float(r.x)

def entropy(G, tau):
    W = np.exp(-G / tau); P = W / np.nansum(W, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(P > 0, P * np.log2(P), 0.0), axis=1)
    return H

def spearman(x, y): return np.corrcoef(rankdata(x), rankdata(y))[0, 1]
def pear(x, y): return np.corrcoef(x, y)[0, 1]

def paired_boot(df, stats):
    groups = list(df.groupby("game_key", sort=False).indices.values()); n = len(groups)
    est = {k: f(df.index.values) for k, f in stats.items()}
    vals = {k: [] for k in stats}
    for _ in range(NB):
        idx = np.concatenate([groups[j] for j in rng.integers(0, n, n)])
        for k, f in stats.items(): vals[k].append(f(idx))
    out = {k: [round(est[k], 4)] + [round(x, 4) for x in np.percentile(vals[k], [2.5, 97.5])] for k in stats}
    out["_draws"] = {k: np.array(v) for k, v in vals.items()}; out["_est"] = est
    return out

cells = sorted(f[:-6] for f in os.listdir(mpv_dir) if f.endswith(".jsonl"))
res, frames, taus = {}, [], {}
for c in cells:
    m = pd.read_json(os.path.join(mpv_dir, c + ".jsonl"), lines=True).drop_duplicates(["game_id", "ply"])
    r = pd.read_json(os.path.join(rows_dir, c + ".rows.jsonl"), lines=True)
    m = m[["game_id", "ply", "topk", "eval_after"]].merge(
        r[["game_id", "ply", "entropy", "centipawn_loss", "is_blunder", "n_legal", "eval_before", "self_elo", "best_match"]],
        on=["game_id", "ply"], how="inner").reset_index(drop=True)
    G, gp, intop = prep(m)
    games = m.game_id.unique(); half = dict(zip(games, rng.permutation(len(games)) % 2))
    h = m.game_id.map(half).values
    tA = fit_tau(G[h == 0], gp[h == 0], intop[h == 0]); tB = fit_tau(G[h == 1], gp[h == 1], intop[h == 1])
    tAll = fit_tau(G, gp, intop)
    sf = np.where(h == 0, entropy(G, tB), entropy(G, tA))
    m["sf_entropy"] = sf; m["cell"] = c; m["game_key"] = c + m.game_id.astype(str)
    taus[c] = {"tau_all": round(tAll, 4), "tau_half0": round(tA, 4), "tau_half1": round(tB, 4),
               "games": int(len(games)), "moves": int(len(m)), "share_played_in_top20": round(float(intop.mean()), 4)}
    e, s, y, b = m.entropy.values, m.sf_entropy.values, m.centipawn_loss.values, m.is_blunder.values.astype(float)
    stats = {"rho_maia": lambda i: spearman(e[i], y[i]), "rho_sf": lambda i: spearman(s[i], y[i]),
             "rho_diff": lambda i: spearman(e[i], y[i]) - spearman(s[i], y[i]),
             "r_maia": lambda i: pear(b[i], e[i]), "r_sf": lambda i: pear(b[i], s[i]),
             "r_diff": lambda i: pear(b[i], e[i]) - pear(b[i], s[i]),
             "rho_maia_sf": lambda i: spearman(e[i], s[i])}
    res[c] = paired_boot(m, stats); res[c].update(taus[c])
    print(c, json.dumps({k: v for k, v in res[c].items() if not k.startswith("_")}), flush=True)
    t = attach_clocks(m, parse_pgn(os.path.join(games_dir, c + ".pgn")))
    frames.append(t)

# stratified pooled estimates: move-weighted mean of per-cell values; CI from independent within-cell bootstraps
wts = np.array([res[c]["moves"] for c in cells], float); wts = wts / wts.sum()
strat = {}
for k in ["rho_maia", "rho_sf", "rho_diff", "r_maia", "r_sf", "r_diff", "rho_maia_sf"]:
    est = float(sum(w * res[c]["_est"][k] for w, c in zip(wts, cells)))
    draws = sum(w * res[c]["_draws"][k] for w, c in zip(wts, cells))
    strat[k] = [round(est, 4)] + [round(x, 4) for x in np.percentile(draws, [2.5, 97.5])]
strat["cells_maia_higher_rho"] = int(sum(res[c]["_est"]["rho_diff"] > 0 for c in cells))
strat["cells_maia_higher_r"] = int(sum(res[c]["_est"]["r_diff"] > 0 for c in cells))
strat["cells_rho_diff_ci_excl_0"] = int(sum(res[c]["rho_diff"][1] > 0 for c in cells))
strat["cells_r_diff_ci_excl_0"] = int(sum(res[c]["r_diff"][1] > 0 for c in cells))
res["pooled_stratified"] = strat; print("pooled_stratified", json.dumps(strat), flush=True)
for c in cells: res[c].pop("_draws"); res[c].pop("_est")
T = pd.concat(frames, ignore_index=True)
e, s, y, b = T.entropy.values, T.sf_entropy.values, T.centipawn_loss.values, T.is_blunder.values.astype(float)
NB_p = NB; stats = {"rho_maia": lambda i: spearman(e[i], y[i]), "rho_sf": lambda i: spearman(s[i], y[i]),
     "rho_diff": lambda i: spearman(e[i], y[i]) - spearman(s[i], y[i]),
     "r_maia": lambda i: pear(b[i], e[i]), "r_sf": lambda i: pear(b[i], s[i]),
     "r_diff": lambda i: pear(b[i], e[i]) - pear(b[i], s[i]), "rho_maia_sf": lambda i: spearman(e[i], s[i])}
res["pooled"] = paired_boot(T.reset_index(drop=True), stats); res["pooled"].pop("_draws"); res["pooled"].pop("_est")
print("pooled", json.dumps(res["pooled"]), flush=True)

# combined pooled models (moves with clock data)
U = T[(T.time_spent >= 0) & T.clock_before.notna() & (T.est_time > 0)].copy()
U["abs_eval"] = U.eval_before.abs(); U["clock_frac"] = U.clock_before / U.est_time
U["blitz"] = U.cell.str.startswith("blitz").astype(int)
Z = lambda x: (x - x.mean()) / x.std()
X = pd.DataFrame({k: Z(U[k]) for k in ["entropy", "sf_entropy", "ply", "n_legal", "abs_eval", "self_elo", "clock_frac"]})
X["blitz"] = U.blitz.values
g = U.game_key.astype("category").cat.codes
kw = dict(cov_type="cluster", cov_kwds={"groups": g})
out = {}
for name, cols in [("maia_only", ["entropy"]), ("sf_only", ["sf_entropy"]), ("both", ["entropy", "sf_entropy"])]:
    Xm = sm.add_constant(X[cols + ["ply", "n_legal", "abs_eval", "self_elo", "clock_frac", "blitz"]])
    o = sm.OLS(np.log1p(U.centipawn_loss), Xm).fit(**kw)
    l = sm.Logit(U.is_blunder.astype(int), Xm).fit(disp=0, **kw)
    out[name] = {"ols": {k: [round(o.params[k], 4)] + [round(v, 4) for v in o.conf_int().loc[k]] for k in cols},
                 "ols_r2": round(o.rsquared, 4),
                 "logit_or": {k: [round(float(np.exp(l.params[k])), 4)] + [round(float(np.exp(v)), 4) for v in l.conf_int().loc[k]] for k in cols},
                 "pseudo_r2": round(l.prsquared, 4)}
res["combined"] = out; res["n_moves_combined"] = int(len(U))
print(json.dumps(out, indent=1))
json.dump(res, open(outp + ".json", "w"), indent=1)
T[["cell", "game_id", "ply", "entropy", "sf_entropy", "centipawn_loss", "is_blunder"]].to_pickle(outp + "_moves.pkl")
