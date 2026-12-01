#!/usr/bin/env python3
"""
Extend the 2026 dataset with three more rating bands and a per-player cap.

New cells (1,000 games each): 1100-1300, 2100-2300, 2300-2500, blitz and rapid.
Same rules as run2026_v2 (finalrun_2026.py): Jan-Mar 2026, equal share per month,
rated standard games, Normal or Time forfeit terminations, both players in the
band, Elo gap <= 150, at least 40 plies. New rule: at most --cap games per
player per cell (default 3).

Everything is written to a separate folder (run2026_ext); run2026_v2 is never
modified.

Phases
  sample   One pass over the three local monthly dumps. Each month keeps a
           uniform reservoir of 3x its quota per cell; the cap is then applied
           by taking games in random order and skipping any game that would give
           a player more than --cap games in that cell. Also keeps a small pool
           of rapid 1900-2100 games, used by fixcap.
  fixcap   Applies the same cap to the 8 existing cells. Over-cap games are
           listed in run2026_ext/cap_excluded.json (to be dropped at analysis),
           and replacements (same month where possible) are written to
           run2026_ext/games/<cell>.pgn so they get scored like any other game.
  score    Maia-3 entropy + Stockfish at --depth (default 18) for every cell file
           in run2026_ext/games, using finalrun_2026.score_cell. Resumable.
  mpv      MultiPV-20 engine subset (--mpv-per-cell, default 50) for the 6 new
           cells via rescore_depth.py.
  all      sample -> fixcap -> wait until no rescore_depth.py is running ->
           score -> mpv.
  test     Quick end-to-end check on the first 200k games of each month, into
           run2026_ext_test, at depth 10. Run this first.

Usage (from the MaiaEntropy folder):
  python extend_2026.py test --stockfish /opt/homebrew/bin/stockfish
  caffeinate -i python extend_2026.py all --workers 13 --stockfish /opt/homebrew/bin/stockfish
"""
import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace

import finalrun_2026 as fr

V2_BANDS = [(1300, 1500), (1500, 1700), (1700, 1900), (1900, 2100)]
POOL_CELL = ("rapid", 1900, 2100)          # the one existing cell that needs replacements
TAG_RE = re.compile(r'^\[(\w+) "(.*)"\]$', re.M)


def parse_bands(s):
    return [tuple(int(x) for x in b.split("-")) for b in s.split(",") if b.strip()]


def tags(block):
    return dict(TAG_RE.findall(block))


def game_id(block):
    return tags(block).get("Site", "").rsplit("/", 1)[-1]


def classify(h, block, min_moves, max_gap, bands):
    """Same rules as finalrun_2026.classify, with the bands passed in."""
    event = h.get("Event", "")
    if not event.startswith("Rated"):
        return None
    if "FEN" in h or h.get("Variant", "Standard") != "Standard":
        return None
    if h.get("Termination", "Normal") not in fr.ALLOWED_TERMINATIONS:
        return None
    ev = event.lower()
    speed = next((s for s in fr.SPEEDS if s in ev), None)
    if speed is None:
        return None
    try:
        we, be = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return None
    if abs(we - be) > max_gap:
        return None
    band = next((b for b in bands if b[0] <= we < b[1] and b[0] <= be < b[1]), None)
    if band is None:
        return None
    if fr.count_plies(block) < 2 * min_moves:
        return None
    return (speed, band[0], band[1])


def _sample_month(job):
    month, path, sizes, bands, seed, min_moves, max_gap, scan_limit, report_every = job
    rng = random.Random(f"{seed}-ext-{month}")
    res = {k: [] for k in sizes}
    elig = {k: 0 for k in sizes}
    seen, complete, err, t0 = 0, False, None, time.perf_counter()
    try:
        for h, block in fr.iter_blocks(fr.open_stream(path=path)):
            seen += 1
            if seen % report_every == 0:
                print(f"  [{month}] scanned {seen:,} games, {time.perf_counter() - t0:.0f}s",
                      file=sys.stderr, flush=True)
            if scan_limit and seen >= scan_limit:
                break
            c = classify(h, block, min_moves, max_gap, bands)
            if c is None:
                continue
            key = fr.cell_name(*c)
            if key not in sizes:
                continue
            elig[key] += 1
            item = (h.get("White", "?"), h.get("Black", "?"), block.rstrip())
            if len(res[key]) < sizes[key]:
                res[key].append(item)
            else:
                j = rng.randrange(elig[key])
                if j < sizes[key]:
                    res[key][j] = item
        complete = True
    except Exception as exc:
        err = repr(exc)
    return {"month": month, "res": res, "elig": elig, "seen": seen, "complete": complete,
            "error": err, "seconds": round(time.perf_counter() - t0)}


def apply_cap(per_month, quota_by_month, cap, rng):
    """per_month: list (in month order) of lists of (white, black, block), each a
    uniform sample. Take games in random order, skipping any that would give a
    player more than `cap` games; month quotas first, then any shortfall from the
    leftovers of all months."""
    count, kept, leftovers = collections.Counter(), [], []
    for items, q in zip(per_month, quota_by_month):
        items = items[:]
        rng.shuffle(items)
        taken = 0
        for w, b, blk in items:
            if taken < q and w != b and count[w] < cap and count[b] < cap:
                kept.append(blk); count[w] += 1; count[b] += 1; taken += 1
            else:
                leftovers.append((w, b, blk))
    short = sum(quota_by_month) - len(kept)
    for w, b, blk in leftovers:
        if short <= 0:
            break
        if w != b and count[w] < cap and count[b] < cap:
            kept.append(blk); count[w] += 1; count[b] += 1; short -= 1
    return kept


def phase_sample(a):
    gdir = os.path.join(a.out_dir, "games")
    pdir = os.path.join(a.out_dir, "pool")
    os.makedirs(gdir, exist_ok=True); os.makedirs(pdir, exist_ok=True)
    new = [fr.cell_name(s, lo, hi) for s in fr.SPEEDS for lo, hi in a.bands]
    if all(os.path.exists(os.path.join(gdir, k + ".pgn")) for k in new):
        print("new cells already sampled; skipping sample phase", file=sys.stderr)
        return
    months = a.months.split(",")
    paths = a.paths.split(",") if a.paths else [f"lichess_db_standard_rated_{m}.pgn.zst" for m in months]
    for p in paths:
        if not os.path.exists(p):
            sys.exit(f"missing {p}")
    base, extra = divmod(a.per_cell, len(months))
    mq = [base + (1 if i < extra else 0) for i in range(len(months))]
    pool_key = fr.cell_name(*POOL_CELL)
    jobs = []
    for m, p, q in zip(months, paths, mq):
        sizes = {k: q * a.oversample for k in new}
        sizes[pool_key] = a.pool_per_month
        jobs.append((m, p, sizes, a.bands + [POOL_CELL[1:]], a.seed, 20, 150,
                     a.scan_limit, a.report_every))
    print(f"sampling {len(new)} new cells, {a.per_cell} per cell ({'+'.join(map(str, mq))}), "
          f"cap {a.cap} per player, from {', '.join(paths)}", file=sys.stderr, flush=True)
    with Pool(len(jobs)) as pool:
        results = pool.map(_sample_month, jobs)
    report = {"months": [{k: r[k] for k in ("month", "seen", "complete", "error", "seconds")} for r in results],
              "cells": {}}
    for k in new:
        rng = random.Random(f"{a.seed}-cap-{k}")
        kept = apply_cap([r["res"][k] for r in results], mq, a.cap, rng)
        with open(os.path.join(gdir, k + ".pgn"), "w") as fh:
            for blk in kept:
                fh.write(blk + "\n\n")
        report["cells"][k] = {"kept": len(kept), "eligible_per_month": [r["elig"][k] for r in results]}
        el = " + ".join(format(r["elig"][k], ",") for r in results)
        print(f"  {k}: kept {len(kept)} (eligible per month: {el})", file=sys.stderr)
    with open(os.path.join(pdir, pool_key + ".pgn"), "w") as fh:
        for r in results:
            for _w, _b, blk in r["res"][pool_key]:
                fh.write(blk + "\n\n")
    with open(os.path.join(a.out_dir, "sample_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    for r in results:
        if not r["complete"]:
            print(f"WARNING {r['month']} incomplete: {r['error']}", file=sys.stderr)


def phase_fixcap(a):
    out = os.path.join(a.out_dir, "cap_excluded.json")
    if os.path.exists(out):
        print("cap already applied to existing cells; skipping fixcap", file=sys.stderr)
        return
    excluded, replaced = {}, {}
    for s in fr.SPEEDS:
        for lo, hi in V2_BANDS:
            key = fr.cell_name(s, lo, hi)
            blocks = list(fr.iter_pgn_texts(os.path.join(a.v2_dir, "games", key + ".pgn")))
            rng = random.Random(f"{a.seed}-fixcap-{key}")
            order = list(range(len(blocks))); rng.shuffle(order)
            count, drop = collections.Counter(), []
            for i in order:
                t = tags(blocks[i]); w, b = t.get("White"), t.get("Black")
                if count[w] < a.cap and count[b] < a.cap:
                    count[w] += 1; count[b] += 1
                else:
                    drop.append(i)
            if not drop:
                continue
            excluded[key] = [game_id(blocks[i]) for i in drop]
            have = {game_id(x) for x in blocks}
            pool_path = os.path.join(a.out_dir, "pool", key + ".pgn")
            pool = list(fr.iter_pgn_texts(pool_path)) if os.path.exists(pool_path) else []
            rng.shuffle(pool)
            new = []
            for i in drop:
                month = tags(blocks[i]).get("UTCDate", "")[:7]
                cands = sorted(pool, key=lambda x: tags(x).get("UTCDate", "")[:7] != month)
                for c in cands:
                    t = tags(c); w, b = t.get("White"), t.get("Black")
                    if game_id(c) not in have and count[w] < a.cap and count[b] < a.cap:
                        new.append(c.rstrip()); have.add(game_id(c)); pool.remove(c)
                        count[w] += 1; count[b] += 1
                        break
            replaced[key] = [game_id(x) for x in new]
            if new:
                with open(os.path.join(a.out_dir, "games", key + ".pgn"), "w") as fh:
                    for blk in new:
                        fh.write(blk + "\n\n")
            print(f"  {key}: dropped {len(drop)} over-cap games, {len(new)} replacements",
                  file=sys.stderr)
    with open(out, "w") as fh:
        json.dump({"cap": a.cap, "excluded": excluded, "replacements": replaced}, fh, indent=1)


def phase_score(a):
    args = SimpleNamespace(out_dir=a.out_dir, depth=a.depth, skip_plies=fr.SKIP_PLIES,
                           blunder_pawns=fr.BLUNDER_PAWNS, clamp_eval=10.0, workers=a.workers,
                           stockfish=a.stockfish, hash=a.hash, resume=True)
    print(f"scoring {a.out_dir} at depth {a.depth}, {a.workers} workers", file=sys.stderr, flush=True)
    for f in sorted(os.listdir(os.path.join(a.out_dir, "games"))):
        m = re.fullmatch(r"(blitz|rapid)_(\d+)-(\d+)\.pgn", f)
        if m:
            fr.score_cell(m.group(1), int(m.group(2)), int(m.group(3)), args)


def phase_mpv(a, multipv=20, per_cell=25):
    cells = [fr.cell_name(s, lo, hi) for s in fr.SPEEDS for lo, hi in a.bands]
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2_engine_subsample", "rescore_depth.py"), "--run-dir", a.out_dir, "--cells", ",".join(cells),
           "--depth", str(a.depth), "--multipv", str(multipv), "--per-cell", str(per_cell),
           "--workers", str(a.workers), "--stockfish", a.stockfish, "--hash", str(a.hash)]
    subprocess.run(cmd, check=True)


def wait_for_rescore():
    first = True
    while subprocess.run(["pgrep", "-f", "[r]escore_depth.py"], capture_output=True).returncode == 0:
        if first:
            print(time.strftime("%H:%M"), "waiting for the running rescore_depth.py to finish...",
                  file=sys.stderr, flush=True)
            first = False
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["sample", "fixcap", "score", "mpv", "all", "test"])
    ap.add_argument("--out-dir", default="run2026_ext")
    ap.add_argument("--v2-dir", default="run2026_v2")
    ap.add_argument("--bands", default="1100-1300,2100-2300,2300-2500")
    ap.add_argument("--months", default="2026-01,2026-02,2026-03")
    ap.add_argument("--paths", default=None, help="local .pgn.zst files, one per month")
    ap.add_argument("--per-cell", type=int, default=1000)
    ap.add_argument("--cap", type=int, default=3)
    ap.add_argument("--oversample", type=int, default=3)
    ap.add_argument("--pool-per-month", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--scan-limit", type=int, default=0)
    ap.add_argument("--report-every", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--depth", type=int, default=18)
    ap.add_argument("--mpv-per-cell", type=int, default=50, help="games per new cell in the MultiPV-20 subset")
    a = ap.parse_args()
    a.bands = parse_bands(a.bands)

    if a.phase == "test":
        a.out_dir, a.scan_limit, a.per_cell, a.pool_per_month = "run2026_ext_test", 200_000, 3, 10
        a.depth, a.workers, a.report_every = 10, 4, 100_000
        phase_sample(a); phase_fixcap(a); phase_score(a); phase_mpv(a, multipv=5, per_cell=1)
        print("\nTEST OK. Delete run2026_ext_test when done.", file=sys.stderr)
        return
    if a.phase in ("sample", "all"):
        phase_sample(a)
    if a.phase in ("fixcap", "all"):
        phase_fixcap(a)
    if a.phase == "all":
        wait_for_rescore()
    if a.phase in ("score", "all"):
        phase_score(a)
    if a.phase in ("mpv", "all"):
        phase_mpv(a, per_cell=a.mpv_per_cell)


if __name__ == "__main__":
    main()
