"""
Clock-based analysis: thinking time and time pressure vs Maia-3 entropy.

Usage:
    python clock_analysis.py run/games run/results

Joins each per-move result row (game_id, ply) to the [%clk] comment for that
move in the original PGN, then reports per cell:

  1. Spearman rho between entropy and seconds spent on the move,
     with a cluster-bootstrap 95% CI (resampling whole games).
  2. Blunder rate and entropy-blunder point-biserial r, split by whether
     the mover was under time pressure (< 10% of base time left before moving).
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, rankdata

N_BOOT = 2000
LOW_CLOCK_FRAC = 0.10
rng = np.random.default_rng(0)

HDR = re.compile(r'^\[(\w+) "(.*)"\]$')
CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")


def parse_pgn(path):
    """game_id -> (base_seconds, increment_seconds, [clock after each ply])."""
    games, headers, moves = {}, {}, []

    def flush():
        if headers.get("Site"):
            gid = headers["Site"].rsplit("/", 1)[-1]
            base, inc = headers.get("TimeControl", "0+0").split("+")
            clocks = [int(h) * 3600 + int(m) * 60 + float(s)
                      for h, m, s in CLK.findall(" ".join(moves))]
            games[gid] = (float(base), float(inc), clocks)

    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = HDR.match(line)
            if m:
                if moves:
                    flush()
                    headers, moves = {}, []
                headers[m.group(1)] = m.group(2)
            elif line.strip():
                moves.append(line)
    if moves:
        flush()
    return games


def attach_clocks(rows, games):
    spent, before, base_col, est_col = [], [], [], []
    for gid, ply in zip(rows["game_id"], rows["ply"]):
        g = games.get(gid)
        if g is None or ply >= len(g[2]):
            spent.append(np.nan); before.append(np.nan); base_col.append(np.nan); est_col.append(np.nan)
            continue
        base, inc, clk = g
        prev = clk[ply - 2] if ply >= 2 else base   # mover's clock before this move
        spent.append(prev + inc - clk[ply])
        before.append(prev)
        base_col.append(base)
        est_col.append(base + 40 * inc)   # Lichess estimated game duration
    rows = rows.assign(time_spent=spent, clock_before=before, base_time=base_col, est_time=est_col)
    return rows.dropna(subset=["time_spent"])


def spearman(x, y):
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def cluster_ci(df, stat):
    idx = df.groupby("game_id").indices
    groups = list(idx.values())
    n = len(groups)
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([groups[i] for i in rng.integers(0, n, n)])
        vals.append(stat(df.iloc[pick]))
    return np.percentile(vals, [2.5, 97.5])


def analyse(cell, rows):
    rows = rows[rows["time_spent"] >= 0]   # drop rare clock glitches
    ent = rows["entropy"].to_numpy()

    rho = spearman(ent, rows["time_spent"].to_numpy())
    lo, hi = cluster_ci(rows, lambda d: spearman(d["entropy"].to_numpy(),
                                                 d["time_spent"].to_numpy()))

    low = rows["clock_before"] < LOW_CLOCK_FRAC * rows["base_time"]
    out = {"cell": cell, "moves": len(rows),
           "rho_time": rho, "rho_lo": lo, "rho_hi": hi,
           "median_sec": rows["time_spent"].median(),
           "pct_low": 100 * low.mean()}
    for name, mask in (("normal", ~low), ("low", low)):
        sub = rows[mask]
        out[f"blunder_{name}"] = 100 * sub["is_blunder"].mean()
        out[f"pb_{name}"] = pointbiserialr(sub["is_blunder"], sub["entropy"])[0]
        out[f"cpl_rho_{name}"] = spearman(sub["entropy"].to_numpy(),
                                          sub["centipawn_loss"].to_numpy())
    return out


def main(games_dir, results_dir):
    results = []
    for pgn in sorted(glob.glob(os.path.join(games_dir, "*.pgn"))):
        cell = os.path.basename(pgn)[:-4]
        games = parse_pgn(pgn)
        rpath = os.path.join(results_dir, cell + ".rows.jsonl")
        if not os.path.exists(rpath):
            rpath = os.path.join(results_dir, cell + ".json")
            data = json.load(open(rpath))
            data = next(v for v in data.values() if isinstance(v, list)) \
                if isinstance(data, dict) else data
            rows = pd.DataFrame(data)
        else:
            rows = pd.read_json(rpath, lines=True)
        joined = attach_clocks(rows, games)
        print(f"{cell}: {len(rows):,} rows, {len(joined):,} matched to clocks",
              file=sys.stderr)
        results.append(analyse(cell, joined))

    df = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    print("\n1. Entropy vs seconds spent on the move (Spearman, cluster-bootstrap 95% CI)")
    for r in results:
        print(f"  {r['cell']:<17} rho = {r['rho_time']:.3f} "
              f"[{r['rho_lo']:.3f}, {r['rho_hi']:.3f}]   "
              f"median time/move {r['median_sec']:.1f}s   n = {r['moves']:,}")

    print(f"\n2. Time pressure (< {LOW_CLOCK_FRAC:.0%} of base time left before moving)")
    print(f"  {'cell':<17} {'%moves low':>10} | {'blunder% normal':>15} {'low':>6} | "
          f"{'pb r normal':>11} {'low':>6} | {'CPL rho normal':>14} {'low':>6}")
    for r in results:
        print(f"  {r['cell']:<17} {r['pct_low']:>9.1f}% | "
              f"{r['blunder_normal']:>14.2f}% {r['blunder_low']:>5.2f}% | "
              f"{r['pb_normal']:>11.3f} {r['pb_low']:>6.3f} | "
              f"{r['cpl_rho_normal']:>14.3f} {r['cpl_rho_low']:>6.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python clock_analysis.py run/games run/results")
    main(sys.argv[1], sys.argv[2])
