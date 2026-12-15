# TODO

Goal: make SoberChess **stronger overall** (not only at blitz), ending with an
**NNUE** evaluation built from scratch.

Ground rules:

- Every change that should affect strength gets tested in a match against the
  previous version (SPRT, see [docs/TOOLS.md](docs/TOOLS.md#measuring-strength))
  and is kept only if it wins.
- Every constant says where its value came from (`origin:` tags, see
  [docs/ORIGINS.md](docs/ORIGINS.md)). Copied values get replaced by tuned or
  derived ones over time.

Order: 0 → 1 → 2 → 3 → 4 → 5 → 6. Each step's tools feed the next.

## 0. SPRT script

- [x] `scripts/sprt.sh <base-ref>`: build the base in a `git worktree` and the
  working tree, then run fastchess with fixed settings. Replaces the
  copy-paste recipe in docs/TOOLS.md.
- [x] Two modes: **gain** (`elo0=0 elo1=5`) for strength changes, and
  **non-regression** (`elo0=-5 elo1=0`) for refactors that shouldn't change
  play.
- [ ] Re-run `scripts/elo.sh` after each batch of improvements, and
  `scripts/calibrate_strength.sh` afterwards: skill levels are built on the
  full-strength search.

## 1. Time management and search

### Bugs

- [ ] fastchess warns "Bestmove does not match beginning of last PV": the
  move played isn't the first move of the last `info ... pv` line. Seen at
  1+0.01 (2026-12-10); probably the PV reported from a search stopped
  partway.

### Time management (found while testing, 2026-12-09)

The engine never loses on time: 0 time losses in 438 games, it stays inside
even a 5 ms clock, and it answers `stop` in under 1 ms. But it spends its
clock badly:

- [x] **It overshoots its own plan by 2.5×.** With 60 s on the clock it plans
  about 2 s per move (`soft`) but uses 5–6 s, because it starts another
  iteration just before `soft` runs out and then runs until `hard` (3× soft).
  Fix: don't start an iteration that probably can't finish. Measure how much
  longer each depth takes than the last, and decide from that.
  Done in PR #40: +17.9 ± 8.5 Elo at 40+0.4.
- [ ] **Hard limit too generous.** 3× soft lets one move eat a big chunk of
  the clock.
- [ ] **Assumes 30 moves left (`DEFAULT_MOVES_TO_GO`, a copied folklore
  value).** Plan for the remaining game length better, and lean more on the
  increment.
- [ ] **Spend more time when the best move keeps changing** between
  iterations, and less when it's stable.
- [ ] `ucinewgame` with a 1 GB hash takes about 130 ms (clearing the table).
  Fine for now; worth knowing for bullet.

Measured with `scripts/timing.py`; run it before and after a change.

### Search

Known techniques; their constants (reductions, margins) get `origin:` tags
and are tuned, not taken from other engines.

- [ ] Null-move pruning
- [ ] Late move reductions (LMR)
- [ ] Aspiration windows
- [ ] Reverse futility pruning and futility pruning
- [ ] Late move pruning
- [ ] Static exchange evaluation (SEE): order captures, skip losing ones in quiescence
- [ ] Better transposition-table replacement (keep deeper entries), smaller entries
- [ ] Check extensions are already in; consider singular extensions much later

## 2. Speed

Test each with perft, unchanged node counts in `bench`, and a non-regression
SPRT.

- [ ] Make/unmake instead of copying the 280-byte board for every move
  - [x] `Board::make` / `Board::unmake` with `Undo`; perft uses it (2x faster)
  - [ ] The search (after the search-stack branches merge); null move too
  - [ ] Pins and checkers, so most moves need no legality test
- [ ] Magic bitboards for sliders instead of ray loops. Find our own magic
  numbers with a search, don't paste published ones.
- [ ] Set-wise pawn moves: all pushes and captures with a few shifts of the
  pawn bitboard, then loop over target squares only (now one pawn at a
  time). Perft must stay identical. A good exercise to write by hand.
- [ ] Shrink `Move` from 24 bytes to 2–4 (LEARNING.md exercise B)

## 2b. Multithreading (Lazy SMP)

For real games on several cores. Tests stay single-threaded: `Threads` is 1
by default.

- [x] Lockless shared transposition table (XOR check, 16-byte slots).
- [x] `Threads` UCI option; helpers search the same position, sharing the
  table; the main thread keeps time and picks the move. Weakened play uses
  one thread.
- [ ] SPRT at 1 thread: the smaller entries (3x more per MB) changed bench
  from 3,965,088 to 3,895,623 nodes. Should not lose (non-regression).
- [ ] Measure scaling: 4 threads vs 1 at the same time control, on the VM.
- [ ] Make helpers explore more widely (for example skip some depths), then
  measure again.

## 3. Texel tuning

Fit the hand-written evaluation's numbers to game results. It is also the
first half of the NNUE work: the same data, loss function and optimiser, with
no hidden layer.

- [ ] **Data:** self-play generator (`sober-chess datagen`): play games from
  random openings at a fixed node count, record FEN, search score and final
  result. Skip positions in check and with a capture as best move. Only our
  own games, no outside datasets.
- [ ] Turn the `const` tables in `eval.rs` into one parameter vector the
  tuner can change and the engine can embed.
- [ ] Separate middlegame and endgame tables for knight, bishop, rook and queen.
- [ ] **Start from neutral values** (flat piece-square tables, simple
  material), so the result owes nothing to the copied tables.
- [ ] Tuner: minimise `(result − sigmoid(K·eval))²`, with K fitted first.
- [ ] SPRT: tuned vs current. Tag the results `origin: measured`.

## 4. NNUE

An NNUE replaces the hand-written evaluation with a small neural network that
is cheap to update move by move. **Built from scratch:** weights start
random, trained only on SoberChess's own games, no pretrained network, no
outside data. The machine this was planned on has 4 CPU cores, 7 GB RAM, no
usable GPU and no PyTorch, so everything is in Rust with no dependencies.

- [ ] **Data:** the Texel generator, scaled up to 10–50 million positions
  (hours of CPU).
- [ ] **Balanced random openings in `datagen`.** A data check (2026-12-11) found
  White winning 45% vs Black 33%, and an average score of ±3.5–4.6 pawns: the
  8 random opening moves often hand one side a big edge. Fix: after the random
  moves, search the position briefly and keep it only if the score is close to
  equal (within a margin, `origin: guess`, e.g. ±1 pawn); otherwise draw
  another opening. Our own engine decides what's balanced, so it stays from
  scratch (no outside opening book; `8moves_v3.pgn` is for testing only).
- [ ] **Cap or down-weight lopsided positions** in training (|score| above a
  few pawns, games played out to mate), and check whether that helps the net.
- [ ] **Network:** start simple, `768 → 128 → 1` (12 piece types × 64
  squares, one accumulator per side to move: "perspective" net), clipped
  ReLU, output scaled to centipawns. Sizes are a starting guess.
- [ ] **Trainer:** extend the Texel trainer: sparse input, Adam, target = mix
  of game result and search score, run on 4 threads. Save weights quantised
  to `i16`/`i8`; derive the scales from those ranges and write the working
  down.
- [ ] **Inference in the engine:** accumulators updated in `put_piece` and
  `remove_piece` (add or subtract one column of weights), evaluate = one
  dot product.
- [ ] **The net is a replaceable file**, `sober.nnue`: a small custom binary
  format (header with magic, version and layer sizes; little-endian `i16`
  weights; checksum). The engine loads it from `EvalFile` or beside the
  binary, and falls back to the hand-written evaluation if it's missing or
  broken. Swapping nets = replacing the file. Possibly embed a good default
  later.
- [ ] **GPU training** (Colab or Kaggle T4): a separate PyTorch trainer that
  reads our data and writes the same `sober.nnue` format, so the CPUs stay
  free for data generation and SPRTs. Still from scratch: random weights, our
  own data only. A test checks the engine's evaluation matches the trainer's
  on sample positions.
- [ ] Name nets with small steps: the next one is **v1.1**.
- [ ] **Keep both evaluations**, switchable with a UCI option, so the
  hand-written one remains for learning and comparison.
- [ ] **Test:** SPRT against the tuned hand-written evaluation, **at a time
  control** (not fixed nodes: the net is slower per node). A first small net
  may lose. Then iterate: more data, data from the NNUE engine itself, a
  bigger hidden layer.
- [ ] Recalibrate skill levels afterwards (noise is added to the eval).

## 5. Endgame tablebases (optional)

**From scratch: generate our own** with retrograde analysis (start from every
mate and work backwards), instead of downloading Syzygy and probing it with a
borrowed library.

- [ ] 3- and 4-piece endings first: small, minutes to generate, all our code.
- [ ] Our own file format and probe in the engine (root and search).
- [ ] Then 5-piece if it pays off: GBs of data and hours on the test machine.
- [ ] Small gain for the work (endings with few pieces are rare), so it comes
  after NNUE.
- [ ] Cheaper first use: let fastchess adjudicate games with tablebases to
  speed up SPRT matches. No engine code needed.

## 6. After 0.2.0: towards 3000 (agreed 2026-12-14)

0.2.0 is about 2841 ± 23 on the CCRL Blitz scale ([docs/ELO.md](docs/ELO.md)).
In this order, each step SPRT-tested; fine-tuning comes last.

- [ ] **Merge `search-v2`** (passed as a whole: +163 at 8+0.08, +161 at
  40+0.4), after its one-step SPRTs show what each part adds.
- [ ] **Faster data generation**, before the big run:
  - [ ] Adjudication in `datagen`: end a game once the result is clear
    (both sides' scores agree it's won or dead drawn), instead of playing to
    mate or move 400. Measure the speed-up on existing data first.
  - [ ] Fewer nodes a move (2,500 instead of 5,000)? Only if a small A/B
    test (same net trained on each) shows the cheaper data is as good.
  - [ ] More cores: the main VM at 13 OCPUs, perhaps the free ARM VM.
- [ ] **About 1 billion positions** (~10 million games) from current
  `master`, in compressed chunks of ~100M. Train early nets on the first
  ~300M while the rest is generated, to check that more data pays.
- [ ] **Trainer for big data:** read training data from disk in chunks
  (it won't fit in memory), save and resume (Colab sessions end), a learning
  rate that drops in steps, stop when validation stops improving.
- [ ] **Bigger nets, as a ladder:** 256, 512 and 1024 hidden on the same
  data, each SPRT against the current net at a time control. Bigger is slower
  per position, so only a match shows which size wins.
- [ ] **King buckets** (input weights chosen by the own king's square) and
  **output buckets** (by material; net v2.1 tried them: +16 at STC).
- [ ] **Search additions**, one SPRT each: correction history (correct the
  evaluation where it tends to be wrong, e.g. by pawn structure), capture
  history, continuation history over 2–4 plies, ProbCut, internal iterative
  reductions, razoring, mate-distance pruning.
- [ ] **SPSA tuning** of the search constants still tagged
  `origin: guess`, once the search stops changing.
- [ ] **Re-measure** on CCRL Blitz with the same five opponents and method
  ([docs/ELO-METHOD.md](docs/ELO-METHOD.md)). Goal: 3000.

## Also: UCI completeness

Things GUIs and users expect from a standard engine. None blocks normal use;
do them between the steps above, after the running SPRTs finish. Most order
first.

- [ ] **Pondering** (`go ponder`, `ponderhit`): think on the opponent's time.
  Today `ponderhit` is accepted but ignored. Needs the clock to start at
  `ponderhit`, not at `go ponder`. SPRT with pondering on for both sides.
- [x] **`Move Overhead` option**: the time safety margin, 0–5000 ms
  (default `MOVE_OVERHEAD_MS`, 30 ms). Slow GUIs and online play need more.
- [ ] **`MultiPV`**: report the best N lines, for analysis tools. Search
  each root move outside the previous best lines.
- [x] **`Clear Hash`** button: empties the transposition table without a new game.
- [x] **`go mate <n>`** and **`go searchmoves <moves>`**.
- [ ] **Chess960** (`UCI_Chess960`): castling written as king-takes-rook,
  random back ranks. Rating lists run Chess960 lists too.
