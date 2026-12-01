#!/usr/bin/env python3
"""Merge Maia rows (entropy etc.) with depth-18 Stockfish re-score; drop capped games.
usage: merge_d18.py <rows_dir> <rescore_dir> <cap_excluded.json> <out_dir> cell [cell...]"""
import json, os, sys
import pandas as pd
rows_dir, rs_dir, capf, out = sys.argv[1:5]; cells = sys.argv[5:]
os.makedirs(out, exist_ok=True)
excl = {g for v in json.load(open(capf))["excluded"].values() for g in v}
for c in cells:
    r = pd.read_json(os.path.join(rows_dir, c + ".rows.jsonl"), lines=True)
    s = pd.read_json(os.path.join(rs_dir, c + ".jsonl"), lines=True)
    s = s.drop_duplicates(["game_id", "ply"])
    n0 = len(r)
    r = r.drop(columns=[k for k in ("eval_before", "eval_after", "eval_swing", "centipawn_loss", "is_blunder") if k in r])
    m = r.merge(s[["game_id", "ply", "eval_before", "eval_after", "cpl", "is_blunder", "best_match"]],
                on=["game_id", "ply"], how="inner").rename(columns={"cpl": "centipawn_loss"})
    m = m[~m.game_id.isin(excl)]
    print(c, "rows", n0, "merged", len(m), "games", m.game_id.nunique(), "excluded", n0 - len(m), file=sys.stderr)
    m.to_json(os.path.join(out, c + ".rows.jsonl"), orient="records", lines=True)
