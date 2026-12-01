#!/usr/bin/env python3
"""
2026 VERSION of finalrun.py.
  * Samples several monthly dumps (default Jan-Mar 2026, all after Maia-3's
    training window of Jan 2023 - Jul 2025), each read IN FULL and in parallel.
  * Within each month, games are reservoir-sampled uniformly, with an equal
    share of each cell's quota per month (e.g. 334 + 333 + 333 = 1000).
  * Games lost on time ("Time forfeit") are INCLUDED; abandoned games and
    rules infractions are still excluded.
Defaults: --months 2026-01,2026-02,2026-03 --per-cell 1000 --out-dir run2026_v2.
  * Minimum length is now counted in real plies (min 40), fixing the old
    '.'-counting check that let games of a few moves through.

Blunder / Maia-3 policy-entropy pipeline over Lichess games.

Two phases, both in this file.

  sample  Stream a monthly Lichess dump, keep games matching one of 8 cells
          (4 rating bands x 2 time controls), write them to disk as PGN.
          One pass over the stream fills all 8 cells at once.

  score   For each cell, run every game through Stockfish (evaluation, blunder
          detection) and Maia-3 (policy distribution, entropy), parallelised
          across games. Writes one JSON per cell.

  all     sample, then score.

Cells
-----
  rating bands : 1300-1500, 1500-1700, 1700-1900, 1900-2100
  speeds       : blitz, rapid
  Both players must fall in the same band, so the opponent rating fed to Maia
  doesn't drift within a cell.

Rating bands are an analysis convenience only. Maia-3 is a single checkpoint
that takes rating as a continuous input, and each player's actual Elo from the
PGN header is what gets passed at inference time -- never the band midpoint.

CENTIPAWN LOSS IS SIGNED
------------------------
Evaluations are from White's perspective, so the direction of a swing says who
lost ground: White moved and the eval fell, or Black moved and it rose. Taking
abs() of the difference discards that and marks swings that went in the mover's
FAVOUR as blunders by the mover. Two searches one ply apart disagree often
enough -- the later one effectively sees a ply further -- that those false
positives are common in tactical positions. So the swing is sign-normalised to
whoever moved (positive = the mover lost ground) and clipped at zero. The raw
signed value is kept in `eval_swing`; a lot of large negative values there means
the search depth is too shallow to be stable.

THE FINAL MOVE IS SCORED
------------------------
The loop evaluates the position *before* each move, so it can only score a move
once it has seen the position that follows. Ending the loop after the last push
would leave the final move of every game unscored -- and a game that ended
because of a blunder loses its single most important row. The position after the
last move is therefore evaluated once more after the loop. Terminal positions
are scored directly rather than handed to Stockfish, which cannot search a
board with no legal moves.

Usage
-----
  python finalrun.py sample --month 2024-01 --per-cell 1000
  python finalrun.py score --workers 8
  python finalrun.py all --month 2024-01 --per-cell 1000 --workers 8

  # Always do this first:
  python finalrun.py all --month 2024-01 --per-cell 25 --workers 8 \
      --out-dir pilot --stockfish /opt/homebrew/bin/stockfish

Requires: pip install torch python-chess zstandard
          plus maia3 (pip install . from the cloned repo)
          plus stockfish
"""

import argparse
import contextlib
import glob
import io
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.request
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn
import torch
import zstandard

from maia3.dataset import get_legal_moves_mask
from maia3.uci import Maia3UCIEngine, parse_args as maia3_parse_args


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAIA_MODEL = "maia3-79m"

# Depth 14 rather than 18. A 2-pawn swing is normally resolved well before 18,
# and each extra level costs roughly 1.5-2x. Validate before trusting it: score
# a handful of games at 14 and at 18 and count how many blunders reclassify.
DEPTH = 14

SKIP_PLIES = 16          # ignore the opening; no engine work is done there
BLUNDER_PAWNS = 2.0      # swing against the mover that counts as a blunder
MATE_SCORE = 10000       # centipawns assigned to a forced mate

BANDS = [(1300, 1500), (1500, 1700), (1700, 1900), (1900, 2100)]
SPEEDS = ["blitz", "rapid"]

ALLOWED_TERMINATIONS = {"Normal", "Time forfeit"}
HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')
DB_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{}.pgn.zst"


def cell_name(speed, lo, hi):
    return f"{speed}_{lo}-{hi}"


def all_cells():
    return [(s, lo, hi) for s in SPEEDS for lo, hi in BANDS]


# ---------------------------------------------------------------------------
# Phase 1: sampling
# ---------------------------------------------------------------------------

def open_stream(url=None, path=None):
    """Text-mode line iterator over a decompressed .pgn.zst, local or remote."""
    if path:
        raw = open(path, "rb")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "maia-entropy/1.0"})
        raw = urllib.request.urlopen(req)
    reader = zstandard.ZstdDecompressor().stream_reader(raw)
    return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")


def iter_blocks(lines):
    """Yield (headers, raw_text) per game.

    Headers are pulled with a regex and only accepted games are ever handed to
    python-chess, which matters when the great majority are rejected.
    """
    headers, block, in_moves = {}, [], False
    for line in lines:
        if line.startswith("["):
            if in_moves and block:
                yield headers, "".join(block)
                headers, block, in_moves = {}, [], False
            m = HEADER_RE.match(line.strip())
            if m:
                headers[m.group(1)] = m.group(2)
            block.append(line)
        else:
            if line.strip():
                in_moves = True
            block.append(line)
    if block and headers:
        yield headers, "".join(block)


_COMMENT_RE = re.compile(r"\{[^}]*\}")
_MOVENO_RE = re.compile(r"\d+\.(?:\.\.)?")
_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def count_plies(block):
    """Number of half-moves in a PGN game block.

    The old check counted '.' characters, which also matched Black's '12...'
    move numbers, dates and the lichess.org URL, so games of only a few moves
    passed a 20-move minimum. This strips headers, {comments} and move numbers
    and counts the remaining SAN tokens.
    """
    body = "\n".join(l for l in block.split("\n") if not l.startswith("["))
    body = _MOVENO_RE.sub(" ", _COMMENT_RE.sub(" ", body))
    return sum(1 for t in body.split() if t not in _RESULTS)


def classify(h, block, min_moves, max_gap):
    """Return (speed, lo, hi) if the game belongs in a cell, else None."""
    event = h.get("Event", "")
    if not event.startswith("Rated"):
        return None
    if "FEN" in h or h.get("Variant", "Standard") != "Standard":
        return None
    if h.get("Termination", "Normal") not in ALLOWED_TERMINATIONS:
        return None

    ev = event.lower()
    speed = next((s for s in SPEEDS if s in ev), None)
    if speed is None:
        return None

    try:
        we, be = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return None
    if abs(we - be) > max_gap:
        return None

    band = next((b for b in BANDS if b[0] <= we < b[1] and b[0] <= be < b[1]), None)
    if band is None:
        return None

    if count_plies(block) < 2 * min_moves:      # min_moves full moves = 2x plies
        return None

    return (speed, band[0], band[1])


def _sample_month(job):
    """Reservoir-sample one monthly dump. Runs in its own process."""
    import random
    month, url, path, quotas, seed, min_moves, max_gap, report_every = job
    rng = random.Random(f"{seed}-{month}")
    reservoirs = {k: [] for k in quotas}
    eligible = {k: 0 for k in quotas}
    seen, complete, last_date, error = 0, False, "?", None
    t0 = time.perf_counter()
    try:
        stream = open_stream(url=None if path else url, path=path)
        for headers, block in iter_blocks(stream):
            seen += 1
            if seen % report_every == 0:
                print(f"  [{month}] scanned {seen:,} games in {time.perf_counter() - t0:.0f}s, "
                      f"now at {last_date}", file=sys.stderr, flush=True)
            cell = classify(headers, block, min_moves, max_gap)
            if cell is None:
                continue
            last_date = headers.get("UTCDate", last_date)
            key = cell_name(*cell)
            eligible[key] += 1
            res, q = reservoirs[key], quotas[key]
            if len(res) < q:
                res.append(block.rstrip())
            else:
                j = rng.randrange(eligible[key])
                if j < q:
                    res[j] = block.rstrip()
        complete = True
    except Exception as exc:          # network drop etc.: keep what we have
        error = repr(exc)
    return {"month": month, "reservoirs": reservoirs, "eligible": eligible, "seen": seen,
            "complete": complete, "last_date": last_date, "error": error,
            "seconds": time.perf_counter() - t0}


def phase_sample(args):
    """Sample per_cell games per cell, split equally across several months."""
    games_dir = os.path.join(args.out_dir, "games")
    os.makedirs(games_dir, exist_ok=True)
    keys = [cell_name(*c) for c in all_cells()]
    paths = {k: os.path.join(games_dir, k + ".pgn") for k in keys}
    if all(os.path.exists(p) for p in paths.values()):
        print("games already sampled; skipping sample phase "
              "(delete the games folder to resample)", file=sys.stderr)
        return

    months = [m.strip() for m in args.months.split(",") if m.strip()]
    local = [p.strip() for p in args.paths.split(",")] if args.paths else [None] * len(months)
    if len(local) != len(months):
        sys.exit("--paths must list one file per month, in the same order as --months")

    # equal share of each cell's quota per month (remainder to the first months)
    base, extra = divmod(args.per_cell, len(months))
    month_quota = [base + (1 if i < extra else 0) for i in range(len(months))]

    jobs = [(m, DB_URL.format(m), p, {k: q for k in keys}, args.seed, args.min_moves,
             args.max_elo_gap, args.report_every) for m, p, q in zip(months, local, month_quota)]
    print(f"sampling {args.per_cell} games per cell from {', '.join(months)} "
          f"({' + '.join(map(str, month_quota))} per month), in parallel. "
          f"Each month is read in full, so expect this to take a few hours.", file=sys.stderr)

    with Pool(processes=len(jobs)) as pool:
        results = pool.map(_sample_month, jobs)

    for k in keys:
        with open(paths[k], "w") as fh:
            for r in results:
                for block in r["reservoirs"][k]:
                    fh.write(block + "\n\n")

    print("", file=sys.stderr)
    for r in results:
        status = "whole month" if r["complete"] else f"INCOMPLETE - stopped at {r['last_date']} ({r['error']})"
        print(f"{r['month']}: scanned {r['seen']:,} games in {r['seconds']:.0f}s ({status})",
              file=sys.stderr)
    for k in keys:
        kept = sum(len(r["reservoirs"][k]) for r in results)
        elig = " + ".join(f"{r['eligible'][k]:,}" for r in results)
        print(f"  {k}: kept {kept} (eligible per month: {elig})", file=sys.stderr)


# ---------------------------------------------------------------------------
# Maia-3 policy
# ---------------------------------------------------------------------------

def build_maia(device="cpu"):
    """Load Maia3UCIEngine without entering its stdin loop."""
    base = ["--model", MAIA_MODEL, "--device", device, "--no-use-amp"]
    cfg = None
    for argv in (base + ["--use-uci-history"], base + ["--use_uci_history"], base):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                cfg = maia3_parse_args(argv)
            break
        except SystemExit:
            continue
    if cfg is None:
        raise RuntimeError("could not build a Maia3 config; check flag names")
    eng = Maia3UCIEngine(cfg)
    eng.ensure_model_loaded()
    return eng


@torch.no_grad()
def maia_policy(maia, uci_prefix, self_elo, oppo_elo):
    """{uci_move: probability} for the position reached by uci_prefix.

    Fed as a move list rather than a FEN so the model gets the real move history
    it was trained on; cmd_position also rebuilds the history stack, which is
    why the position is set through it rather than by assigning to maia.board.
    """
    line = "position startpos"
    if uci_prefix:
        line += " moves " + " ".join(uci_prefix)
    maia.cmd_position(line)

    dev = maia.cfg.device
    legal = get_legal_moves_mask(maia.board, maia.all_moves_dict).to(dev)
    if not bool(legal.any()):
        return {}

    tokens = maia._tokens_from_history(maia.history).unsqueeze(0).to(dev)
    s = torch.tensor([self_elo], dtype=torch.long, device=dev)
    o = torch.tensor([oppo_elo], dtype=torch.long, device=dev)

    logits_move, _v, _ = maia.model(tokens, s, o)
    # Mask before the softmax: illegal moves go to -inf, come out at exactly 0,
    # and the legal moves sum to 1 with no renormalization.
    logits = logits_move[0].float().masked_fill(~legal, float("-inf"))
    probs = torch.softmax(logits, dim=-1)

    dist = {}
    for idx in torch.nonzero(probs).flatten().tolist():
        mv = maia._move_from_index(idx)
        if mv is not None:
            dist[mv.uci()] = probs[idx].item()
    return dist


def entropy_bits(probs):
    return -sum(p * math.log2(p) for p in probs if p > 0)


# ---------------------------------------------------------------------------
# Phase 2: scoring
# ---------------------------------------------------------------------------

def terminal_eval(board):
    """Evaluation of a finished position, from White's perspective, in pawns.

    Stockfish cannot search a board with no legal moves, so checkmate and draws
    are scored directly instead of being handed to the engine.
    """
    if board.is_checkmate():
        # The side to move has been mated.
        return -MATE_SCORE / 100 if board.turn == chess.WHITE else MATE_SCORE / 100
    return 0.0  # stalemate, insufficient material, repetition, 75-move


def analyse_game(game, maia, engine, game_id, depth, skip_plies,
                 blunder_pawns, clamp_eval):
    """Score one game. Returns (rows, series).

    ALIGNMENT: every column in a row describes the same position -- the one the
    move was chosen from. A row labelled ply N carries the policy statistics of
    the position at ply N and the evaluation swing caused by the move played
    there.
    """
    board = game.board()
    moves = list(game.mainline_moves())

    try:
        w_elo = int(game.headers.get("WhiteElo", ""))
        b_elo = int(game.headers.get("BlackElo", ""))
    except ValueError:
        return [], None

    evals, ents, played, tops, nlegal = {}, {}, {}, {}, {}
    best_uci, played_uci = {}, {}   # Stockfish's top move and the move played, per ply
    rows, uci_prefix = [], []
    white_blunders, black_blunders = [], []
    limit = chess.engine.Limit(depth=depth)

    def clamp(ev):
        if clamp_eval is None:
            return ev
        return max(-clamp_eval, min(clamp_eval, ev))

    def emit(prev):
        """Emit the row for the move played at ply `prev`.

        Requires evals at prev and prev+1, and policy stats at prev.
        """
        if prev not in evals or (prev + 1) not in evals or prev not in ents:
            return
        mover_white = (prev % 2 == 0)
        # Sign-normalised to the mover: positive means the mover lost ground.
        swing = (evals[prev] - evals[prev + 1]) if mover_white \
                else (evals[prev + 1] - evals[prev])
        cpl = max(0.0, swing)
        blunder = int(cpl > blunder_pawns)
        if blunder:
            (white_blunders if mover_white else black_blunders).append(prev)

        rows.append({
            "game_id": game_id,
            "ply": prev,
            "mover": "white" if mover_white else "black",
            "self_elo": w_elo if mover_white else b_elo,
            "oppo_elo": b_elo if mover_white else w_elo,
            "entropy": round(ents[prev], 4),
            "eval_before": round(evals[prev], 3),
            "eval_after": round(evals[prev + 1], 3),
            "eval_swing": round(swing, 3),
            "centipawn_loss": round(cpl, 3),
            "is_blunder": blunder,
            "played_move_prob": round(played[prev], 6),
            "top_move_prob": round(tops[prev], 6),
            "n_legal": nlegal[prev],
            "best_move": best_uci.get(prev),
            "best_match": int(best_uci.get(prev) == played_uci.get(prev)),
        })

    for movenum, move in enumerate(moves):
        # Analysis starts at skip_plies so that ply skip_plies can serve as the
        # evaluation baseline; the first emitted row is the move played there.
        # Everything earlier is opening book, where the policy is
        # near-deterministic and carries no rating signal.
        if movenum >= skip_plies:
            if board.turn == chess.WHITE:
                self_elo, oppo_elo = w_elo, b_elo
            else:
                self_elo, oppo_elo = b_elo, w_elo

            dist = maia_policy(maia, uci_prefix, self_elo, oppo_elo)
            ents[movenum] = entropy_bits(dist.values())
            played[movenum] = dist.get(move.uci(), 0.0)
            tops[movenum] = max(dist.values()) if dist else 0.0
            nlegal[movenum] = len(dist)

            # MultiPV 1: Maia supplies the distribution, so Stockfish only has
            # to supply the evaluation of the position itself.
            info = engine.analyse(board, limit)
            pv = info.get("pv")
            best_uci[movenum] = pv[0].uci() if pv else None
            played_uci[movenum] = move.uci()
            evals[movenum] = clamp(
                info["score"].pov(chess.WHITE).score(mate_score=MATE_SCORE) / 100)

            emit(movenum - 1)

        board.push(move)
        uci_prefix.append(move.uci())

    # The position after the last move, so the final move gets scored too. A
    # game that ended because of a blunder would otherwise lose its most
    # important row.
    last = len(moves) - 1
    if moves and last >= skip_plies:
        if board.is_game_over():
            evals[last + 1] = clamp(terminal_eval(board))
        else:
            # Resignation, timeout, agreement: still a searchable position.
            info = engine.analyse(board, limit)
            evals[last + 1] = clamp(
                info["score"].pov(chess.WHITE).score(mate_score=MATE_SCORE) / 100)
        emit(last)

    series = {
        "evals": evals, "entropies": ents,
        "white_blunders": white_blunders, "black_blunders": black_blunders,
        "white_elo": w_elo, "black_elo": b_elo,
    }
    return rows, series


# Per-worker globals, built once per process.
_MAIA = None
_ENGINE = None
_OPTS = None


def init_worker(stockfish, hash_mb, opts):
    global _MAIA, _ENGINE, _OPTS
    # One core per worker. Without this every worker's torch grabs every core
    # and they fight each other.
    torch.set_num_threads(1)
    _OPTS = opts
    _MAIA = build_maia("cpu")
    _ENGINE = chess.engine.SimpleEngine.popen_uci(stockfish)
    # Stockfish's parallel search scales sublinearly, so one thread per worker
    # across many games beats many threads on one game.
    _ENGINE.configure({"Threads": 1, "Hash": hash_mb})


def score_one(item):
    idx, text = item
    try:
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            return None, [], "unparseable"
        site = game.headers.get("Site", "")
        gid = site.rsplit("/", 1)[-1] if site else f"game{idx}"
        rows, _series = analyse_game(game, _MAIA, _ENGINE, gid, **_OPTS)
        return gid, rows, None
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {exc}"


def iter_pgn_texts(path):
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


def score_cell(speed, lo, hi, args):
    key = cell_name(speed, lo, hi)
    pgn_path = os.path.join(args.out_dir, "games", key + ".pgn")
    if not os.path.exists(pgn_path):
        print(f"  {key}: no PGN file, skipping", file=sys.stderr)
        return

    results_dir = os.path.join(args.out_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    jsonl_path = os.path.join(results_dir, key + ".rows.jsonl")
    json_path = os.path.join(results_dir, key + ".json")

    # Rows are appended to JSONL as each game finishes, so an interrupted run
    # loses at most one game. The JSON is assembled from it at the end.
    done = set()
    if args.resume and os.path.exists(jsonl_path):
        with open(jsonl_path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["game_id"])
                except Exception:
                    continue
        print(f"  {key}: resuming, {len(done)} games already scored",
              file=sys.stderr)
    elif os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    def jobs():
        for i, text in enumerate(iter_pgn_texts(pgn_path)):
            if done and any(f'/{g}"' in text for g in done):
                continue
            yield i, text

    opts = dict(depth=args.depth, skip_plies=args.skip_plies,
                blunder_pawns=args.blunder_pawns, clamp_eval=args.clamp_eval)

    t0 = time.perf_counter()
    n_games = n_rows = n_blunders = n_err = 0

    with open(jsonl_path, "a") as out, \
         Pool(args.workers, initializer=init_worker,
              initargs=(args.stockfish, args.hash, opts)) as pool:
        for gid, rows, err in pool.imap_unordered(score_one, jobs(), chunksize=1):
            if err:
                n_err += 1
                if n_err <= 5:
                    print(f"    skipped: {err}", file=sys.stderr)
                continue
            if not rows:
                continue
            for r in rows:
                out.write(json.dumps(r) + "\n")
            out.flush()
            n_games += 1
            n_rows += len(rows)
            n_blunders += sum(r["is_blunder"] for r in rows)

            if n_games % 25 == 0:
                el = time.perf_counter() - t0
                print(f"    {n_games} games  {n_rows:,} rows  "
                      f"{n_blunders} blunders  {n_games / el * 3600:.0f} games/hr",
                      file=sys.stderr)

    # Assemble the cell JSON from everything on disk, including earlier runs.
    all_rows = []
    with open(jsonl_path) as fh:
        for line in fh:
            try:
                all_rows.append(json.loads(line))
            except Exception:
                continue

    games = {r["game_id"] for r in all_rows}
    blunders = sum(r["is_blunder"] for r in all_rows)
    negatives = sum(1 for r in all_rows if r["eval_swing"] < 0)
    payload = {
        "cell": key,
        "speed": speed,
        "elo_low": lo,
        "elo_high": hi,
        "model": MAIA_MODEL,
        "depth": args.depth,
        "skip_plies": args.skip_plies,
        "blunder_pawns": args.blunder_pawns,
        "clamp_eval": args.clamp_eval,
        "n_games": len(games),
        "n_rows": len(all_rows),
        "n_blunders": blunders,
        "blunder_rate": round(blunders / len(all_rows), 5) if all_rows else None,
        # Share of moves where the eval moved in the mover's favour. A large
        # value means the search is unstable at this depth.
        "negative_swing_rate": round(negatives / len(all_rows), 5) if all_rows else None,
        "rows": all_rows,
    }
    with open(json_path, "w") as fh:
        json.dump(payload, fh)

    el = time.perf_counter() - t0
    print(f"  {key}: {len(games)} games, {len(all_rows):,} rows, "
          f"{blunders} blunders ({payload['blunder_rate']}), "
          f"neg-swing {payload['negative_swing_rate']}, "
          f"{n_err} errors, {el:.0f}s -> {json_path}", file=sys.stderr)


def phase_score(args):
    print(f"scoring with {args.workers} workers, depth {args.depth}, "
          f"{MAIA_MODEL}", file=sys.stderr)
    for speed, lo, hi in all_cells():
        score_cell(speed, lo, hi, args)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["sample", "score", "all"])
    ap.add_argument("--out-dir", default="run2026_v2")

    # sampling
    ap.add_argument("--months", default="2026-01,2026-02,2026-03",
                    help="Comma-separated Lichess dumps to sample, as YYYY-MM")
    ap.add_argument("--paths", default=None,
                    help="Comma-separated local .pgn.zst files instead of streaming, "
                         "one per month in the same order as --months")
    ap.add_argument("--per-cell", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2024,
                    help="Random seed for reservoir sampling")
    ap.add_argument("--max-elo-gap", type=int, default=150)
    ap.add_argument("--min-moves", type=int, default=20)
    ap.add_argument("--report-every", type=int, default=200000)

    # scoring
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stockfish", default="stockfish",
                    help="Path to the Stockfish binary. PyCharm's terminal "
                         "often has a different PATH than your shell, so pass "
                         "the full path if a bare name is not found.")
    ap.add_argument("--hash", type=int, default=256,
                    help="Stockfish hash per worker, MB")
    ap.add_argument("--depth", type=int, default=DEPTH)
    ap.add_argument("--skip-plies", type=int, default=SKIP_PLIES)
    ap.add_argument("--blunder-pawns", type=float, default=BLUNDER_PAWNS)
    ap.add_argument("--clamp-eval", type=float, default=10.0,
                    help="Clamp evaluations to +/- this many pawns before "
                         "computing swings. A mate is 100 pawns, and the final "
                         "move of a game is now scored, so every checkmate "
                         "produces a 100-pawn swing without a clamp. Try 10.")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.phase in ("sample", "all"):
        phase_sample(args)

    if args.phase in ("score", "all"):
        # Fail loudly here. A missing binary raises inside the Pool
        # initializer, and multiprocessing respawns dead workers forever --
        # thousands of tracebacks from one missing file.
        if shutil.which(args.stockfish) is None and not os.path.exists(args.stockfish):
            sys.exit(f"stockfish not found at {args.stockfish!r}. Install it "
                     f"(brew install stockfish) or pass --stockfish /full/path")
        phase_score(args)


if __name__ == "__main__":
    main()