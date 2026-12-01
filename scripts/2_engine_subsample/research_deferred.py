#!/usr/bin/env python3
"""Re-search every deferred/fallback position (sf_restart >= 3) to full depth 18, MultiPV 20,
with a fresh Stockfish and no time limit. One position per worker. Resumable: results are
appended to slow_done_mac.jsonl and positions already there (or in slow_done.jsonl) are skipped.
usage: python slow_mac.py [workers] [stockfish]"""
import glob, io, json, os, sys, time
from multiprocessing import Pool
import chess, chess.engine, chess.pgn
from rescore_depth import split_pgn
SF = sys.argv[2] if len(sys.argv) > 2 else "/opt/homebrew/bin/stockfish"
W = int(sys.argv[1]) if len(sys.argv) > 1 else 13
MATE, CLAMP = 10000, 10.0
clamp = lambda v: max(-CLAMP, min(CLAMP, v))

def run(t):
    b = chess.Board()
    for m in t["moves"]:
        b.push_uci(m)
    e = chess.engine.SimpleEngine.popen_uci(SF); e.configure({"Threads": 1, "Hash": 256})
    k = min(20, b.legal_moves.count()); t0 = time.time()
    infos = e.analyse(b, chess.engine.Limit(depth=18), multipv=k); e.quit()
    if isinstance(infos, dict):
        infos = [infos]
    lines = [(i["pv"][0].uci(), clamp(i["score"].pov(chess.WHITE).score(mate_score=MATE) / 100))
             for i in infos if i.get("pv") and "score" in i]
    return {"cell": t["cell"], "game_id": t["game_id"], "ply": t["ply"], "lines": lines,
            "depth": infos[0].get("depth"), "seconds": round(time.time() - t0, 1)}

if __name__ == "__main__":
    done = set()
    for f in ("slow_done.jsonl", "slow_done_mac.jsonl"):
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l); done.add((r["cell"], r["game_id"], r["ply"]))
    todo = []
    for f in sorted(glob.glob("run2026_*/rescore/depth18_mpv20_subset/*.jsonl")):
        run_dir = f.split("/")[0]; cell = os.path.basename(f)[:-6]
        bad = set()
        for l in open(f):
            r = json.loads(l)
            if r.get("sf_restart", 0) >= 3:
                bad.add((r["game_id"], r["ply"]))
        if not bad:
            continue
        moves = {}
        for txt in split_pgn(f"{run_dir}/games/{cell}.pgn"):
            g = chess.pgn.read_game(io.StringIO(txt)); gid = g.headers["Site"].rsplit("/", 1)[-1]
            if any(b[0] == gid for b in bad):
                moves[gid] = [m.uci() for m in g.mainline_moves()]
        for gid, ply in sorted(bad):
            if (cell, gid, ply) not in done:
                todo.append({"cell": cell, "game_id": gid, "ply": ply, "moves": moves[gid][:ply]})
    print(f"{len(todo)} positions to search, {W} workers", flush=True)
    with Pool(W) as p, open("slow_done_mac.jsonl", "a") as fh:
        for k, r in enumerate(p.imap_unordered(run, todo), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"  {k}/{len(todo)} {r['cell']} {r['game_id']} ply {r['ply']}: {r['seconds']} s", flush=True)
    print("SLOW DONE", flush=True)
