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

Order: 0 → 1 → 2 → 3 → 4 → 5. Each step's tools feed the next.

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

- [ ] **It overshoots its own plan by 2.5×.** With 60 s on the clock it plans
  about 2 s per move (`soft`) but uses 5–6 s, because it starts another
  iteration just before `soft` runs out and then runs until `hard` (3× soft).
  Fix: don't start an iteration that probably can't finish. Measure how much
  longer each depth takes than the last, and decide from that.
  - **Tried (branch `time-management`, 2026-12-10):** predict the next
    iteration's time from the average node growth and don't start it if it
    won't finish by `soft`. Overshoot fell from 2.4x to 1.4x of plan, but
    the SPRT went **−14.5 ± 16.6 Elo after 1,257 games** (LLR −0.97,
    stopped early): the saved time stays on the clock unused. Next: raise
    the planned time per move so the saving is spent, then SPRT again.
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
  (`try_move` clones it; that's most of perft's time)
- [ ] Magic bitboards for sliders instead of ray loops. Find our own magic
  numbers with a search, don't paste published ones.
- [ ] Shrink `Move` from 24 bytes to 2–4 (LEARNING.md exercise B)

## 3. Texel tuning

Fit the hand-written evaluation's numbers to game results. It is also the
first half of the NNUE work: the same data, loss function and optimiser, with
no hidden layer.

- [x] **Data:** self-play generator (`sober-chess datagen`): play games from
  random openings at a fixed node count, record FEN, search score and final
  result. Skip positions in check and with a capture as best move. Only our
  own games, no outside datasets.
- [x] Turn the `const` tables in `eval.rs` into one parameter vector the
  tuner can change and the engine can embed.
- [x] Separate middlegame and endgame tables for knight, bishop, rook and queen.
- [x] **Start from neutral values** (flat piece-square tables, simple
  material), so the result owes nothing to the copied tables.
- [x] Tuner: minimise `(result − sigmoid(K·eval))²`, with K fitted first.
  First run: 1.83M positions from 25,000 games; validation error 0.1204
  vs 0.1225 for the previous weights (see docs/VM-LOG.md).
- [ ] SPRT: tuned vs current. Tag the results `origin: measured`.
  Running on the VM (2026-12-10).
- [ ] More data to smooth rarely-used squares (knight in a corner, etc.),
  or a penalty that pulls rarely-seen weights towards zero.

## 4. NNUE

An NNUE replaces the hand-written evaluation with a small neural network that
is cheap to update move by move. **Built from scratch:** weights start
random, trained only on SoberChess's own games, no pretrained network, no
outside data. The machine this was planned on has 4 CPU cores, 7 GB RAM, no
usable GPU and no PyTorch, so everything is in Rust with no dependencies.

- [ ] **Data:** the Texel generator, scaled up to 10–50 million positions
  (hours of CPU).
- [x] **Network** (`src/nnue.rs`): `768 → H → 1` per point of view
  ("perspective"), clipped ReLU, output in centipawns for the side to move.
  `H` defaults to 128 (a guess).
- [x] **Trainer** (`sober-chess nnue-train`, `src/nnue_train.rs`): random
  start, Adam on shuffled mini-batches, target = mix of game result and
  search score, threads. Quantised to `i16`; both scales derived from the
  `i16` range and the trained weights. Checked: gradient vs numerical,
  quantised vs float (0.5 cp mean difference on a first small net).
- [x] **Inference in the engine:** accumulators per ply, updated from the
  parent by the squares that changed; tested equal to a full refresh over
  random games. `EvalFile` UCI option; empty = the hand-written evaluation.
- [ ] **Embed** the network with `include_bytes!` once one beats the
  hand-written evaluation, and release nets like the data (`nets-*`).
- [ ] **Null move** (on the `null-move` branch) must copy the accumulators
  to the next ply when both land together.
- [ ] A first small net (32 hidden, 270k positions, 3 epochs) scored a queen
  up as +28 cp: self-play rarely has such positions. Needs far more data,
  more epochs, and maybe positions with odd material.
- [ ] **Test:** SPRT against the tuned hand-written evaluation, **at a time
  control** (not fixed nodes: the net is slower per node). A first small net
  may lose. Then iterate: more data, data from the NNUE engine itself, a
  bigger hidden layer.
- [ ] Recalibrate skill levels afterwards (noise is added to the eval).

## 5. Endgame tablebases (optional)

- [ ] Small gain (5–6 pieces), large cost: 5-piece Syzygy is about 1 GB,
  6-piece about 150 GB, and a probe is a big job to write ourselves.
- [ ] Cheaper first use: let fastchess adjudicate games with tablebases to
  speed up SPRT matches. No engine code needed.
