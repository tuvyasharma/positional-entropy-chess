#!/usr/bin/env python3
"""Rebuild games/<cell>.pgn from Lichess using the game IDs in data/games.csv.

The analysis scripts read clock times from the PGNs. Usernames are not stored in this
repository, so the games are re-downloaded from Lichess (CC0) by ID instead.

usage: python fetch_pgns.py [data/games.csv] [games]
Uses the public Lichess API (POST /api/games/export/_ids, up to 300 IDs per request,
with clock comments). Requests are paced to respect the API rate limit.
"""
import csv
import os
import sys
import time
import urllib.request
from collections import defaultdict

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "games.csv")
out = sys.argv[2] if len(sys.argv) > 2 else "games"
os.makedirs(out, exist_ok=True)

cells = defaultdict(list)
with open(src) as fh:
    for r in csv.DictReader(fh):
        cells[r["cell"]].append(r["game_id"])

URL = "https://lichess.org/api/games/export/_ids?clocks=true&evals=true&opening=true"
for cell, ids in cells.items():
    path = os.path.join(out, cell + ".pgn")
    with open(path, "w") as fh:
        for i in range(0, len(ids), 300):
            req = urllib.request.Request(URL, data=",".join(ids[i:i + 300]).encode(),
                                         headers={"Accept": "application/x-chess-pgn"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        fh.write(resp.read().decode())
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429:
                        raise
                    time.sleep(60)   # rate limited: wait a minute, as Lichess asks
            time.sleep(2)
    print(cell, len(ids), "games ->", path)
