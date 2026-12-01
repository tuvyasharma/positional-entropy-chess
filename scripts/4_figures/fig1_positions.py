#!/usr/bin/env python3
"""Step 1 of Figure 1: compute Maia-3's full move distribution for the two example positions.

Needs Maia-3 and torch, like the scoring step. The script imports maia_policy() from
1_sample_and_score/finalrun_2026.py, so the distribution is computed exactly as in the main analysis. As a check, the entropy of each distribution is compared with the entropy stored in the
per-move data.

usage: python fig1_positions.py <games_dir> <rows_dir> [fig1_positions.json]
"""
import io
import json
import math
import os
import sys

import chess
import chess.pgn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "1_sample_and_score"))
from finalrun_2026 import build_maia, maia_policy  # noqa: E402

# (figure id, cell, Lichess game ID, ply). Both are rapid 1500-1700 games with White to move.
POSITIONS = [("A", "rapid_1500-1700", "eB1oM6iN", 18),   # low entropy
             ("B", "rapid_1500-1700", "8rQBnuZF", 38)]   # high entropy

games_dir, rows_dir = sys.argv[1:3]
out_path = sys.argv[3] if len(sys.argv) > 3 else "fig1_positions.json"


def find_game(cell, gid):
    with open(os.path.join(games_dir, cell + ".pgn")) as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                raise KeyError(gid)
            if g.headers.get("Site", "").rsplit("/", 1)[-1] == gid:
                return g


def find_row(cell, gid, ply):
    with open(os.path.join(rows_dir, cell + ".rows.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r["game_id"] == gid and r["ply"] == ply:
                return r
    raise KeyError((gid, ply))


maia = build_maia()
out = []
for fid, cell, gid, ply in POSITIONS:
    game, row = find_game(cell, gid), find_row(cell, gid, ply)
    moves = [m.uci() for m in game.mainline_moves()]
    dist = maia_policy(maia, moves[:ply], row["self_elo"], row["oppo_elo"])
    H = -sum(p * math.log2(p) for p in dist.values() if p > 0)
    if abs(H - row["entropy"]) > 0.01:
        sys.exit(f"{fid}: entropy {H:.4f} does not match the stored value {row['entropy']:.4f}")
    out.append({"id": fid, "cell": cell, "game_id": gid, "ply": ply, "prefix": moves[:ply], "played": moves[ply],
                "H": H, "dist": dist, "eval_before": row["eval_before"], "centipawn_loss": row["centipawn_loss"]})
    print(f"{fid}: {gid} ply {ply}  H = {H:.3f} bits (stored {row['entropy']:.3f})")
json.dump(out, open(out_path, "w"), indent=1)
print("wrote", out_path)
