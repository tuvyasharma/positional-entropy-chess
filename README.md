# Positional entropy from a human move-prediction model as a measure of decision difficulty in chess

Code and data for the paper:

> Sharma, T. *Positional Entropy from a Human Move-Prediction Model as a Measure of Decision Difficulty in Chess.* Manuscript submitted for publication.

The study samples 14,000 rated Lichess games (January–March 2026) across seven rating bands (1100–2500) and two time controls (blitz and rapid). For every move from ply 16 onwards it computes:

- the Shannon entropy of the Maia-3 (maia3-79m) move distribution, conditioned on both players' ratings ("positional entropy");
- the centipawn loss of the move played, from Stockfish 19 at depth 18.

It then tests how entropy relates to centipawn loss, blunders (centipawn loss > 200) and thinking time. On a subsample of 150 games per cell, it also compares Maia-3-derived entropy with an entropy derived from Stockfish evaluations (MultiPV 20).

## Repository layout

```
data/
  games.csv                      the 14,000 analysed games: cell, Lichess game ID, date, ratings,
                                 result, time control, termination, ECO (no usernames)
  per_move/<cell>.rows.jsonl.gz  one record per analysed move (889,326 moves)
  engine_subsample/
    engine_subsample_moves.csv.gz  Maia-3- and Stockfish-derived entropy per move (137,426 moves)
    multipv20/<cell>.jsonl.gz      depth-18 MultiPV-20 evaluations for the engine subsample
scripts/
  fetch_pgns.py                  re-download the games from Lichess by ID (needed for clock data)
  1_sample_and_score/            sampling, Maia-3 entropy, Stockfish scoring, depth-convergence test
  2_engine_subsample/            MultiPV-20 re-scoring and the Stockfish-derived entropy comparison
  3_analysis/                    correlations, regressions, robustness checks, supplementary tables
  4_figures/                     Figures 1, 2 and 3
results/                         output files for the tables and figures reported in the paper
```

Cells are named `<time control>_<rating band>`, for example `blitz_1100-1300`.

## Per-move data (`data/per_move`)

Each line is one move decision. All evaluations are in pawns.

| Field | Meaning |
|---|---|
| `game_id` | Lichess game ID |
| `ply` | half-move index from 0 (moves from ply 16 onwards are analysed) |
| `mover` | `white` or `black` |
| `self_elo`, `oppo_elo` | Lichess ratings of the mover and the opponent |
| `entropy` | Maia-3 positional entropy of the position before the move, in bits |
| `top_move_prob`, `played_move_prob` | Maia-3 probability of its most likely move and of the move played |
| `n_legal` | number of legal moves |
| `eval_before`, `eval_after` | Stockfish 19 depth-18 evaluation before and after the move, White's point of view, clamped to ±10; forced mates count as ±10 |
| `centipawn_loss` | evaluation lost by the mover, clamped at 0 (in pawns) |
| `is_blunder` | 1 if `centipawn_loss` > 2.0 |
| `best_match` | 1 if the move played was Stockfish's top move |

## Reproducing the results

Requirements: Python 3.10+ and the packages in `requirements.txt`. Re-running the sampling and scoring steps also needs:

- [Stockfish 19](https://stockfishchess.org);
- [Maia-3](https://github.com/CSSLab/maia3) (`pip install .` from a clone; model `maia3-79m`);
- the Lichess monthly database files for 2026-01 to 2026-03 from <https://database.lichess.org>.

The analysis steps need only the data in this repository plus the PGNs (for clock times):

```bash
pip install -r requirements.txt

# 1. unpack the per-move data
mkdir rows && for f in data/per_move/*.gz; do gunzip -c "$f" > rows/$(basename "$f" .gz); done

# 2. re-download the games (clock times are read from the PGNs)
python scripts/fetch_pgns.py data/games.csv games

# 3. Table 1, Table 2, Tables S2, S3 and S5
bash scripts/3_analysis/run_all.sh games rows

# 4. Tables S6, S7 and the robustness checks in Section 3
python scripts/3_analysis/supplementary_checks.py games rows \
    data/engine_subsample/engine_subsample_moves.csv.gz

# 5. Figures 1, 2 and 3 (Figure 1 needs Maia-3 and torch to compute the example distributions)
python scripts/4_figures/fig1_positions.py games rows fig1_positions.json && python scripts/4_figures/make_fig1.py fig1_positions.json
python scripts/3_analysis/fig_data.py games rows moves.pkl && python scripts/4_figures/make_fig2.py
python scripts/4_figures/make_fig3.py data/engine_subsample/engine_subsample_moves.csv.gz results/eng14.json
```

The engine comparison (Table S4, Figure 3) is `scripts/2_engine_subsample/engine_compare.py`. Run it on the unpacked `multipv20` files.

The full pipeline, from the raw Lichess dumps, is:

1. `finalrun_2026.py`: sampling of the original 8 cells and scoring with Maia-3 and Stockfish.
2. `extend_2026.py`: the 6 additional cells and the cap of 3 games per player per cell.
3. `merge_d18.py`: joins Maia-3 entropy with the depth-18 Stockfish scores.

`depth_convergence.py` is the depth test in Table S1.

## Licences

- Code: MIT (see `LICENSE`).
- Derived data in `data/` and `results/`: CC BY 4.0.
- The underlying games come from the Lichess open database, released under CC0.
- Maia-3 (AGPLv3) and Stockfish (GPLv3) are not included in this repository.
