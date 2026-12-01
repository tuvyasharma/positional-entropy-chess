#!/usr/bin/env python3
"""Step 2 of Figure 1: draw the two example positions from fig1_positions.json (made by fig1_positions.py).

usage: python make_fig1.py [fig1_positions.json] [mean_entropy_bits]
Writes Fig1_positions_AB.png (300 dpi) and Fig1_positions_AB.pdf. Boards are rendered with python-chess
and cairosvg (pip install cairosvg).
"""
import io
import json
import math
import sys

import cairosvg
import chess
import chess.svg
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman"], "font.size": 9,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
INK, MUTED, GREY, OTHER = "#1f1f1d", "#6b6a64", "#c9c8c2", "#e4e3de"
COL = {"A": "#2e8b3e", "B": "#c62828"}
TITLE = {"A": "Position A: low entropy", "B": "Position B: high entropy"}

data = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "fig1_positions.json"))
MEAN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.73   # mean entropy of all 889,326 analysed moves


def winchance(p):   # Lichess eval-bar mapping, pawns -> [-1, 1]
    return 2 / (1 + math.exp(-0.368208 * p)) - 1


def board_image(board, move, colour):
    svg = chess.svg.board(board, size=600, coordinates=False,
                          arrows=[chess.svg.Arrow(move.from_square, move.to_square, color=colour + "d0")],
                          colors={"square light": "#efe9dc", "square dark": "#b9a98c"})
    return mpimg.imread(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_width=1800, output_height=1800)))


W, PW, BS, EB, SCALE_H = 7.16, 3.5, 1.56, 0.10, 0.62
Hh = 2.32 + SCALE_H
fig = plt.figure(figsize=(W, Hh))


def ax_in(x, y, w, h):
    return fig.add_axes([x / W, y / Hh, w / W, h / Hh])


for k, d in enumerate(data):
    fid, c = d["id"], COL[d["id"]]
    X = k * (PW + 0.16)
    b = chess.Board()
    for u in d["prefix"]:
        b.push_uci(u)
    pm = chess.Move.from_uci(d["played"])
    x0, y0 = X + 0.12, SCALE_H + 0.13
    # evaluation bar
    ae = ax_in(x0, y0, EB, BS); ae.set_xlim(0, 1); ae.set_ylim(0, 1); ae.axis("off")
    f = (winchance(d["eval_before"]) + 1) / 2
    ae.add_patch(Rectangle((0, 0), 1, f, color="#f4f3ef", ec="none"))
    ae.add_patch(Rectangle((0, f), 1, 1 - f, color="#3a3a37", ec="none"))
    ae.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec="#8a8a85", lw=0.6))
    ae.axhline(0.5, color="#8a8a85", lw=0.5, ls=":")
    fig.text((x0 + EB / 2) / W, (y0 - 0.04) / Hh, f"{d['eval_before']:+.2f}".replace("-", "−"),
             ha="center", va="top", fontsize=7, color=INK, zorder=10)
    # board with coordinates
    bxl = x0 + EB + 0.12
    axb = ax_in(bxl, y0, BS, BS); axb.imshow(board_image(b, pm, c)); axb.axis("off")
    sq = BS / 8
    for i, f_ in enumerate("abcdefgh"):
        fig.text((bxl + sq * (i + 0.5)) / W, (y0 - 0.035) / Hh, f_, ha="center", va="top", fontsize=7, color=MUTED)
    for r in range(8):
        fig.text((bxl - 0.035) / W, (y0 + sq * (r + 0.5)) / Hh, str(r + 1), ha="right", va="center", fontsize=7, color=MUTED)
    # Maia-3 probabilities: five most likely moves (plus the played move if not among them), rest as "Other"
    dist = sorted(d["dist"].items(), key=lambda x: -x[1])
    top = dist[:5]
    if pm.uci() not in [u for u, _ in top]:
        top = top + [(pm.uci(), d["dist"].get(pm.uci(), 0.0))]
    rest, nrest = 1 - sum(p for _, p in top), len(dist) - len(top)
    labels = [b.san(chess.Move.from_uci(u)) for u, _ in top] + [f"Other ({nrest})"]
    vals = [p * 100 for _, p in top] + [rest * 100]
    cols = [c if u == pm.uci() else GREY for u, _ in top] + [OTHER]
    bx = bxl + BS + 0.62
    bw = X + PW - bx - 0.30
    ax = ax_in(bx, y0 + 0.12, bw, BS - 0.24)
    yy = list(range(len(vals)))[::-1]
    ax.barh(yy, vals, color=cols, height=0.66); ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=8); ax.tick_params(axis="y", length=0, pad=2); ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for t, u in zip(ax.get_yticklabels(), [u for u, _ in top] + [None]):
        t.set_color(INK)
        if u == pm.uci():
            t.set_fontweight("bold"); t.set_color(c)
    for y_, v in zip(yy, vals):
        ax.text(v + 2, y_, ("<0.1%" if v < 0.05 else f"{v:.1f}%"), va="center", fontsize=7, color=INK)
    fig.text((bx - 0.2) / W, (y0 - 0.06) / Hh, "Maia-3 move probabilities", fontsize=7.5, color=MUTED, va="bottom")
    mv = f"{b.fullmove_number}{'.' if b.turn else '...'} {b.san(pm)}"
    cpl = d["centipawn_loss"]
    fig.text(x0 / W, 1 - 0.04 / Hh, f"{TITLE[fid]} ($H$ = {d['H']:.2f} bits)", fontsize=9.5, fontweight="bold", color=INK, va="top")
    fig.text(x0 / W, 1 - 0.23 / Hh, f"Played {mv} (Maia-3 $p$ = {d['dist'][pm.uci()] * 100:.1f}%)", fontsize=8.5, color=c, va="top")
    fig.text(x0 / W, 1 - 0.39 / Hh, f"Centipawn loss = {cpl * 100:.0f}" + (" (blunder)" if cpl > 2 else ""), fontsize=8.5, color=c, va="top")

# entropy scale
sx0, sx1 = 0.9, W - 0.9
axs = ax_in(sx0, 0.22, sx1 - sx0, 0.22); axs.set_xlim(0, 5); axs.set_ylim(0, 1)
for s in ["left", "right", "top"]:
    axs.spines[s].set_visible(False)
axs.spines["bottom"].set_position(("data", 0.25)); axs.spines["bottom"].set_color("#8a8a85"); axs.spines["bottom"].set_linewidth(0.8)
axs.set_yticks([]); axs.set_xticks([0, 1, 2, 3, 4, 5]); axs.tick_params(axis="x", labelsize=7.5, colors=MUTED, length=3, pad=1)
axs.set_xlabel("Positional entropy (bits)", fontsize=8, color=INK, labelpad=1)
axs.plot([MEAN, MEAN], [0.25, 0.95], color=MUTED, lw=0.9, ls=(0, (2, 1.5)))
axs.text(MEAN, 1.0, f"Mean = {MEAN:.2f} bits", ha="center", va="bottom", fontsize=7.5, color=MUTED)
for d in data:
    c = COL[d["id"]]
    axs.plot([d["H"]], [0.40], marker="v", ms=7, color=c, clip_on=False, zorder=5)
    axs.text(d["H"], 0.60, f"{d['id']} ({d['H']:.2f})", ha="center", va="bottom", fontsize=8, color=c, fontweight="bold")
fig.savefig("Fig1_positions_AB.png", dpi=300)
fig.savefig("Fig1_positions_AB.pdf")
print("wrote Fig1_positions_AB.png and .pdf")
