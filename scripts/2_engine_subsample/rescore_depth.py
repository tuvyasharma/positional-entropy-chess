#!/usr/bin/env python3
"""
Re-score every game of a run at a new Stockfish depth (and optionally MultiPV).

Entropy is NOT recomputed: it is joined later from the existing results files,
so Maia is not needed. Evaluation rules match finalrun_2026.py exactly: White's
point of view, forced mate = 100 pawns, clamp to +/-10 pawns, first 16 plies
skipped, final move scored, CPL = max(0, sign-normalised swing), blunder =
CPL > 2 pawns. One Stockfish per worker, Threads=1, Hash=256 MB.

Extra fields per move (all from the mover's point of view):
  best_move     Stockfish's preferred move in the position
  played        the move actually played
  best_match    1 if the played move was Stockfish's top move
  top3_match    1 if it was among the top 3 (needs --multipv >= 3)
  gap12         best minus second-best evaluation, pawns (needs --multipv >= 2)
  topk          evaluations of the top-k moves, pawns, best first (for engine entropy)

Resumable: each cell has its own output file; finished games are skipped on
restart, and games are processed round-robin across cells so a partial run stays
balanced. Stop with Ctrl+C at any time and rerun the same command to continue.

Examples (from the MaiaEntropy folder):
  # full re-score, all games, single PV
  caffeinate -i python rescore_depth.py --depth 18 --workers 8 --stockfish /opt/homebrew/bin/stockfish
  # engine-comparison subset, top 5 moves
  caffeinate -i python rescore_depth.py --depth 18 --multipv 5 --per-cell 125 --workers 8 \
      --stockfish /opt/homebrew/bin/stockfish
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import io
import chess
import chess.engine
import chess.pgn

CELLS = [f"{s}_{lo}-{lo + 200}" for s in ("blitz", "rapid") for lo in (1300, 1500, 1700, 1900)]
SKIP_PLIES, CLAMP, MATE = 16, 10.0, 10000
_ENGINE, _ARGS = None, None


def clamp(v):
    return max(-CLAMP, min(CLAMP, v))


def _start_engine():
    global _ENGINE
    _ENGINE = chess.engine.SimpleEngine.popen_uci(_ARGS.stockfish)
    _ENGINE.configure({"Threads": 1, "Hash": _ARGS.hash})


def init(args):
    global _ARGS
    _ARGS = args
    _start_engine()


_RESTARTS = {}   # ply -> fallback level used in the current game (0 = normal search)


def _timed(board, k, depth):
    """Search with a wall-clock cap. Returns (infos, finished)."""
    t = time.time()
    infos = _ENGINE.analyse(board, chess.engine.Limit(depth=depth, time=_ARGS.stall_seconds), multipv=k)
    return infos, time.time() - t < _ARGS.stall_seconds - 1


def _fresh(hash_mb):
    global _ENGINE
    try:
        _ENGINE.quit()
    except Exception:
        pass
    _ENGINE = chess.engine.SimpleEngine.popen_uci(_ARGS.stockfish)
    _ENGINE.configure({"Threads": 1, "Hash": hash_mb})


def _search(board, k):
    """Depth-limited search exactly as before. If it has not finished within --stall-seconds,
    stop, mark the position as deferred (sf_restart = 8) and restart Stockfish with an empty
    hash for the next position. Deferred positions are re-searched separately to the full
    depth with a fresh engine and no time limit, and their values replaced before analysis."""
    infos, ok = _timed(board, k, _ARGS.depth)
    if ok:
        return infos
    _RESTARTS[board.ply()] = 8
    _fresh(_ARGS.hash)
    return infos


def analyse(board):
    """Return (best_eval_white, best_move_uci, [(move_uci, eval_white), ...] best first)."""
    if board.is_game_over():
        v = (-MATE / 100 if board.turn == chess.WHITE else MATE / 100) if board.is_checkmate() else 0.0
        return clamp(v), None, []
    k = min(_ARGS.multipv, board.legal_moves.count())
    infos = _search(board, k)
    if isinstance(infos, dict):
        infos = [infos]
    lines = []
    for inf in infos:
        if "pv" in inf and inf["pv"] and "score" in inf:
            lines.append((inf["pv"][0].uci(), clamp(inf["score"].pov(chess.WHITE).score(mate_score=MATE) / 100)))
    best_eval = lines[0][1]
    return best_eval, lines[0][0], lines


def work(job):
    cell, text = job
    try:
        _RESTARTS.clear()
        game = chess.pgn.read_game(io.StringIO(text))
        gid = game.headers["Site"].rsplit("/", 1)[-1]
        board = game.board()
        moves = list(game.mainline_moves())
        res = {}
        for i, mv in enumerate(moves):
            if i >= SKIP_PLIES:
                res[i] = analyse(board)
            board.push(mv)
        res[len(moves)] = analyse(board)
        rows = []
        for ply in range(SKIP_PLIES, len(moves)):
            white = ply % 2 == 0
            sign = 1 if white else -1
            a, best, lines = res[ply]
            b = res[ply + 1][0]
            swing = (a - b) * sign
            cpl = max(0.0, swing)
            played = moves[ply].uci()
            mover = [round(v * sign, 3) for _, v in lines]          # mover's point of view
            r = {"game_id": gid, "ply": ply, "eval_before": a, "eval_after": b,
                 "cpl": round(cpl, 3), "is_blunder": int(cpl > 2.0),
                 "played": played, "best_move": best, "best_match": int(played == best),
                 "topk": mover, "sf_restart": _RESTARTS.get(ply, 0)}
            if len(lines) >= 2:
                r["gap12"] = round(mover[0] - mover[1], 3)
            if _ARGS.multipv >= 3:
                r["top3_match"] = int(played in [m for m, _ in lines[:3]])
            rows.append(r)
        return cell, gid, rows, None
    except Exception as exc:
        return cell, None, [], f"{type(exc).__name__}: {exc}"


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
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--multipv", type=int, default=1)
    ap.add_argument("--per-cell", type=int, default=0, help="0 = all games; otherwise a random subset")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--stall-seconds", type=float, default=180.0)
    ap.add_argument("--cells", default=",".join(CELLS), help="comma-separated cell names")
    args = ap.parse_args()

    # no game count in the folder name, so a larger --per-cell later adds to the same folder
    tag = f"depth{args.depth}_mpv{args.multipv}" + ("_subset" if args.per_cell else "")
    cells = [c for c in args.cells.split(",") if c]
    out_dir = os.path.join(args.run_dir, "rescore", tag)
    os.makedirs(out_dir, exist_ok=True)
    per_cell = []
    for cell in cells:
        # one RNG per cell, so a larger --per-cell later keeps the same first games
        rng = random.Random(f"{args.seed}-{cell}")
        path = os.path.join(out_dir, cell + ".jsonl")
        done = set()
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    try:
                        done.add(json.loads(line)["game_id"])
                    except Exception:
                        pass
        texts = list(split_pgn(os.path.join(args.run_dir, "games", cell + ".pgn")))
        if args.per_cell:
            texts = rng.sample(texts, min(args.per_cell, len(texts)))
        todo = [(cell, t) for t in texts
                if t.split('[Site "', 1)[1].split('"', 1)[0].rsplit("/", 1)[-1] not in done]
        per_cell.append(todo)
    jobs = []
    for i in range(max([len(x) for x in per_cell] + [0])):
        jobs += [x[i] for x in per_cell if i < len(x)]

    total = len(jobs)
    print(f"{tag}: {total} games to go, {args.workers} workers -> {out_dir}", file=sys.stderr, flush=True)
    handles = {c: open(os.path.join(out_dir, c + ".jsonl"), "a") for c in cells}
    t0 = time.time()
    try:
        with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
            for k, (cell, gid, rows, err) in enumerate(pool.imap_unordered(work, jobs), 1):
                if err:
                    print(f"  error in {cell}: {err}", file=sys.stderr, flush=True)
                    continue
                fh = handles[cell]
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
                if k % 10 == 0 or k == total:
                    el = time.time() - t0
                    print(f"  {k}/{total} games, {el / 3600:.1f} h elapsed, ~{el / k * (total - k) / 3600:.1f} h left",
                          file=sys.stderr, flush=True)
    finally:
        for fh in handles.values():
            fh.close()


if __name__ == "__main__":
    main()
