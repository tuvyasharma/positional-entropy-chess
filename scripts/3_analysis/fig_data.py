"""Collects per-move data with thinking time into moves.pkl, the input for Figure 2.
usage: python fig_data.py <games_dir> <rows_dir> <out.pkl>"""
import os, sys, pandas as pd
from clock_analysis import parse_pgn, attach_clocks
gd, rd, out = sys.argv[1:4]
cells = [f[:-len(".rows.jsonl")] for f in sorted(os.listdir(rd)) if f.endswith(".rows.jsonl")]
fr = []
for c in cells:
    r = pd.read_json(os.path.join(rd, c + ".rows.jsonl"), lines=True)
    t = attach_clocks(r, parse_pgn(os.path.join(gd, c + ".pgn")))
    t["cell"] = c; t["speed"] = c.split("_")[0]; t["band"] = c.split("_")[1]
    fr.append(t[["cell","speed","band","game_id","ply","entropy","centipawn_loss","is_blunder","best_match","time_spent","self_elo"]])
pd.concat(fr, ignore_index=True).to_pickle(out)
print("ok", sum(len(x) for x in fr))
