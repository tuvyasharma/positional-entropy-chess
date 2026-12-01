#!/usr/bin/env python3
"""
Depth-convergence test: how deep does Stockfish need to search before the
results stop changing?

A random sample of games is analysed ONCE per position to a reference depth
(default 26). Stockfish searches by iterative deepening, so that single search
also passes through every shallower depth; the evaluation (and the time taken)
at each depth in --depths is recorded along the way. One search therefore gives
every depth for the cost of the deepest one.

Evaluation rules are identical to finalrun_2026.py: White's point of view,
forced mate = 100 pawns, clamp to +/-10 pawns, first 16 plies skipped, final
move scored, CPL = max(0, sign-normalised swing), blunder = CPL > 2 pawns.
Entropy is taken from the existing results files, so Maia is not needed.

Games are processed in an interleaved random order across the 8 cells and every
finished game is appended to the output immediately, so the run can be stopped
at any time (Ctrl+C) and restarted with the same command: finished games are
skipped and any partial result is still balanced across cells.

Usage (from the MaiaEntropy folder):
    caffeinate -i python depth_convergence.py --workers 8 \
        --stockfish /opt/homebrew/bin/stockfish

Output: run2026_v2/depth_convergence/positions.jsonl (one line per move).
"""
import argparse
import io
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn

CELLS = [f"{s}_{lo}-{lo + 200}" for s in ("blitz", "rapid") for lo in (1300, 1500, 1700, 1900)]
SKIP_PLIES, CLAMP, MATE = 16, 10.0, 10000

_ENGINE, _ARGS = None, None


def clamp(v):
    return max(-CLAMP, min(CLAMP, v))


def terminal(board):
    if board.is_checkmate():
        return -MATE / 100 if board.turn == chess.WHITE else MATE / 100
    return 0.0


def init(args):
    global _ENGINE, _ARGS
    _ARGS = args
    _ENGINE = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    _ENGINE.configure({"Threads": 1, "Hash": args.hash})


def eval_all_depths(board):
    """Return ({depth: eval in pawns}, {depth: ms to finish that depth})."""
    if board.is_game_over():
        v = terminal(board)
        return {d: v for d in _ARGS.depths}, {d: 0 for d in _ARGS.depths}
    want = set(_ARGS.depths)
    ev, ms = {}, {}
    with _ENGINE.analysis(board, chess.engine.Limit(depth=_ARGS.ref_depth)) as an:
        for info in an:
            d, sc = info.get("depth"), info.get("score")
            if d in want and sc is not None and "lowerbound" not in info and "upperbound" not in info:
                ev[d] = clamp(sc.pov(chess.WHITE).score(mate_score=MATE) / 100)
                ms[d] = int(round(info.get("time", 0) * 1000))
    # If a depth was skipped in the output (rare), fall back to the next deeper one.
    for d in sorted(want, reverse=True):
        if d not in ev:
            deeper = [x for x in sorted(ev) if x > d]
            if deeper:
                ev[d], ms[d] = ev[deeper[0]], ms[deeper[0]]
    return ev, ms


def work(job):
    cell, text, entropy = job
    try:
        game = chess.pgn.read_game(io.StringIO(text))
        gid = game.headers["Site"].rsplit("/", 1)[-1]
        board = game.board()
        moves = list(game.mainline_moves())
        evals, times = {}, {}
        for i, mv in enumerate(moves):
            if i >= SKIP_PLIES:
                evals[i], times[i] = eval_all_depths(board)
            board.push(mv)
        evals[len(moves)], times[len(moves)] = eval_all_depths(board)
        rows = []
        for ply in range(SKIP_PLIES, len(moves)):
            if str(ply) not in entropy:
                continue
            white = ply % 2 == 0
            r = {"cell": cell, "game_id": gid, "ply": ply, "entropy": entropy[str(ply)]}
            for d in _ARGS.depths:
                a, b = evals[ply][d], evals[ply + 1][d]
                sw = (a - b) if white else (b - a)
                r[f"cpl{d}"] = round(max(0.0, sw), 3)
                r[f"ms{d}"] = times[ply].get(d, 0)
            rows.append(r)
        return gid, rows, None
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {exc}"


def split_pgn(path):
    block, in_moves = [], False
    with open(path) as fh:
        for line in fh:
            if line.startswith("[") and in_moves and block:
                yield "".join(block)
                block, in_moves = [], False
            if not line.startswith("[") and line.strip():
                in_moves = True
            block.append(line)
    if block:
        yield "".join(block)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="run2026_v2")
    ap.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--per-cell", type=int, default=15)
    ap.add_argument("--ref-depth", type=int, default=26)
    ap.add_argument("--depths", default="12,14,16,18,20,22,24,26")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    args.depths = sorted(int(x) for x in args.depths.split(","))
    if args.ref_depth not in args.depths:
        args.depths.append(args.ref_depth)

    out_dir = os.path.join(args.run_dir, "depth_convergence")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "positions.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["game_id"])
                except Exception:
                    pass

    rng = random.Random(args.seed)
    per_cell_jobs = []
    for cell in CELLS:
        texts = list(split_pgn(os.path.join(args.run_dir, "games", cell + ".pgn")))
        chosen = rng.sample(texts, args.per_cell)
        ent = {}
        with open(os.path.join(args.run_dir, "results", cell + ".rows.jsonl")) as fh:
            for line in fh:
                r = json.loads(line)
                ent.setdefault(r["game_id"], {})[str(r["ply"])] = r["entropy"]
        jobs = []
        for t in chosen:
            gid = t.split('[Site "', 1)[1].split('"', 1)[0].rsplit("/", 1)[-1]
            if gid not in done:
                jobs.append((cell, t, ent.get(gid, {})))
        per_cell_jobs.append(jobs)
    # interleave cells (round robin) so that a partial run stays balanced
    jobs = []
    for i in range(max(len(x) for x in per_cell_jobs)):
        jobs += [x[i] for x in per_cell_jobs if i < len(x)]

    total = len(jobs)
    print(f"{len(done)} games already done; {total} to go; reference depth {args.ref_depth}; "
          f"depths {args.depths}; {args.workers} workers", file=sys.stderr, flush=True)
    t0 = time.time()
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool, open(out_path, "a") as fh:
        for k, (gid, rows, err) in enumerate(pool.imap_unordered(work, jobs), 1):
            if err:
                print(f"  error: {err}", file=sys.stderr, flush=True)
                continue
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            el = time.time() - t0
            print(f"  {k}/{total} games done, {el / 60:.0f} min elapsed, "
                  f"~{el / k * (total - k) / 60:.0f} min left", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
