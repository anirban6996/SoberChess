# NNUE v2.0: how it was made, and what we learned

Net v2.0 is SoberChess's second GPU-trained network. Like v1.1 it starts from
random weights and learns only from SoberChess's own self-play positions: no
pretrained network, no outside games or positions. This time the data comes
from **one build, one evaluation, balanced openings**, and its origin is
recorded next to the file.

Everything needed to check or redo it will be in the GitHub release
`data-nnue-v2.0` (published together with engine v0.2.0, after its tests).
The data card is in [DATA.md](DATA.md).

**Status (2026-12-12):** trained, the engine evaluates exactly as the trainer
does (200/200 positions), and **+207.2 ± 30.5 Elo stronger than net v1.1**
(SPRT passed at 8+0.08, 406 games) and **+211.2 ± 30.8 at 40+0.4** (398 games).

## The method

### 1. Data

One run of `sober-chess datagen` on the main test VM:

| | |
|---|---|
| Command | `datagen 300000 selfplay-nnue-300k.txt threads=16 seed=4000001 evalfile=net-v1.1.nnue` |
| Engine | master `0accfa5` (magic bitboards, NNUE, fixed seeding, balanced openings), playing with **net v1.1** |
| Games | 300,000; 5,000 nodes a move; 8 random opening moves, kept only if the engine scores the position within 1 pawn of equal |
| Positions | 28,790,547 quiet positions, 4 h 36 min |
| Notes file | `selfplay-nnue-300k.txt.notes` (command, commit, seed, net, times), written by `datagen` itself |

### 2. Checking the data

Every line was checked on the small VM, before training:

| Check | v2.0 data | v1.1 data, for comparison |
|---|---|---|
| Lines in the right format, legal-looking positions | all 28.8M | all |
| File cut off mid-write | no | no |
| Clearly winning score (over 3 pawns) agrees with the game result | **99.7%** | 97.7–99.2% |
| White wins / draws / Black wins | **32 / 38 / 29%** | 45 / 22 / 33% |
| White to move | 50.2% | — |
| Repeated positions | **8.3%** (counted while packing) | 43% (the seeding bug) |

### 3. Packing

`trainer/prep_data.py`, only this file: **26,404,984 unique positions**,
2,385,563 repeats dropped, no bad lines. **The v1.1 data was not reused:** it
came from four older builds, two evaluations (one with partly copied tables)
and unbalanced openings. Only training on the new data keeps the net's
teacher clean.

### 4. Network and training

Same network as v1.1 (768 → 2 × 128 → 1, clipped ReLU) and the same trainer,
`trainer/train.py` on a free Colab **T4 GPU**. Three nets were trained, about
14 minutes each (25 s a round) and 22 minutes for the bigger one:

| Net (run name) | Version | Hidden | Result weight | Best round | Validation error after the best round |
|---|---|---|---|---|---|
| `h128` | **v1.2** | 128 | 0.5 | 5 of 30 | flat, then slowly worse |
| `h256` | — | 256 | 0.5 | 4 of 30 | **clearly worse every round** (0.02635 → 0.02704) |
| `h128-rw25` | **v2.0** | 128 | **0.25** | **29 of 30** | **still improving** |

The *result weight* is how much of each training target is the game's
result; the rest is the search score (target = w · result + (1 − w) ·
sigmoid(score / scale), scale 193.1 fitted to this data).

Validation is the last 10% of the packed file: games the training part never
saw, from the same build.

### 5. Converting to integers and checking the engine agrees

| Net | qa | qb | Mean rounding change | Engine = trainer on 200 positions |
|---|---|---|---|---|
| v1.2 | 940 | 262 | 0.63 cp | **200 / 200** |
| `h256` | 1551 | 400 | 0.52 cp | **200 / 200** |
| v2.0 | 635 | 55 | 0.72 cp | **200 / 200** |

### 6. Strength

Quick matches on the laptop: each net against net v1.1, same engine (master
`40d0a72`), 8+0.08, 300 games:

| Net | Elo vs v1.1 | W / L / D |
|---|---|---|
| **v2.0** (`h128-rw25`) | **+244.5 ± 41.9** | 206 / 24 / 70 |
| v1.2 (`h128`) | +130.9 ± 36.0 | 165 / 57 / 78 |
| `h256` | not played (the laptop ran at 93–99 °C; v2.0 had already won clearly) | |

SPRT for v2.0 on the main VM (16 games at a time at 8+0.08, 8 at 40+0.4), same
engine for both sides (master `40d0a72`), only the net differs, gain bounds
[0, 5], our usual adjudication:

| Test | TC | Games | Elo | Pentanomial | LLR | Verdict |
|---|---|---|---|---|---|---|
| STC | 8+0.08 | 406 (W 258, L 41, D 107) | **+207.2 ± 30.5** | 1, 8, 47, 67, 80 | 2.95 | **passed** |
| LTC | 40+0.4 | 398 (W 256, L 40, D 102) | **+211.2 ± 30.8** | 0, 9, 45, 65, 80 | 2.95 | **passed** |

Speed: v2.0 searches as fast as v1.1 (same size; 436k vs 432k positions a
second on the laptop before SIMD).

A Stockfish blunder scan of 25 of v2.0's games (300,000 nodes a position, a
drop of 2+ pawns counts) found no crashes, illegal moves or time losses, and
about one real mistake a game at this speed, mostly in endgames (mating
nets with few pieces).

## What we learned

**1. The result weight mattered most: about +100 Elo.** v1.2 and v2.0 differ
only in it (0.5 vs 0.25). Game results are noisy (one blunder flips a
result) and every position of a game shares one result, so with 300,000
games the net can memorise *which games were won* instead of learning chess.
Leaning on the search score, which differs position by position, removed
the memorising (best round 29 instead of 5) and gained about 100 Elo. The
common choice in other engines' training is similar (mostly score, some
result). New default: 0.25.

**2. Games, not positions, are the real amount of data.** 26M positions
sounded like plenty, but they come from 300,000 games. A bigger net (256)
memorised even sooner. More games is the next lever, and bigger nets wait
until there are many more of them.

**3. Clean data beat mixed data.** v1.2 has v1.1's settings and only the
data changed (one build with a stronger engine, balanced openings, about
twice the unique positions): +131 Elo on its own.

**4. Rounds 20–30 gained little.** The validation error was nearly flat at
the end. A learning rate that drops in steps, and stopping once validation
stops improving, should get the same net sooner (planned).

**5. Process slips.**
- The small VM's duplicate count (a big `sort`) ran out of its 1 GB of
  memory; the out-of-memory killer took the watcher script with it, so the
  main VM was unwatched for about 4 hours. Repeats were counted by the
  packer instead. Heavy sorting stays off the small VM.
- The first blunder scan hit its own time limit and printed nothing; rerun
  on fewer games with output written as it goes.

## Redo it

```sh
gh release download data-nnue-v2.0 -R anirban6996/SoberChess
sha256sum -c data-nnue-v2.0.sha256
gunzip v2.0-data.bin.gz
python3 trainer/train.py v2.0-data.bin --out sober.nnue --hidden 128 --epochs 30 --result-weight 0.25
```

A GPU's floating-point results vary slightly from run to run, so expect a
very similar net, not the same bytes. Check any net against the engine with
its `.check` file, as in [NNUE-V1.1.md](NNUE-V1.1.md).
