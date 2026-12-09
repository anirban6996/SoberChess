# TODO

Two goals: make SoberChess strong at **blitz**, and give it an **NNUE**
evaluation. Every change that should affect strength gets tested in a match
against the previous version (SPRT, see [docs/TOOLS.md](docs/TOOLS.md#measuring-strength))
and is kept only if it wins.

## 1. Blitz

### Time management (found while testing, 2026-12-09)

The engine never loses on time: 0 time losses in 438 games, it stays inside
even a 5 ms clock, and it answers `stop` in under 1 ms. But it spends its
clock badly:

- [ ] **It overshoots its own plan by 2.5×.** With 60 s on the clock it plans
  about 2 s per move (`soft`) but uses 5–6 s, because it starts another
  iteration just before `soft` runs out and then runs until `hard` (3× soft).
  Fix: don't start an iteration that probably can't finish, for example stop
  when `elapsed > soft / 2`, since each depth takes about 2–3× the last.
- [ ] **Hard limit too generous.** 3× soft lets one move eat a big chunk of
  the clock. Try 2×, with a cap such as a tenth of the remaining time.
- [ ] **Assumes 30 moves left (`DEFAULT_MOVES_TO_GO`).** Blitz engines
  usually plan for 20–25 more moves early, fewer as the game goes on, and
  lean more on the increment.
- [ ] **Spend more time when the best move keeps changing** between
  iterations, and less when it's stable.
- [ ] `ucinewgame` with a 1 GB hash takes about 130 ms (clearing the table).
  Fine for now; worth knowing for bullet.

Measured with `scripts/timing.py`; run it before and after a change.

### Search (biggest gains for the effort)

- [ ] Null-move pruning
- [ ] Late move reductions (LMR)
- [ ] Aspiration windows
- [ ] Reverse futility pruning and futility pruning
- [ ] Late move pruning
- [ ] Static exchange evaluation (SEE): order captures, skip losing ones in quiescence
- [ ] Better transposition-table replacement (keep deeper entries), smaller entries
- [ ] Check extensions are already in; consider singular extensions much later

### Speed

- [ ] Make/unmake instead of copying the 280-byte board for every move
  (`try_move` clones it; that's most of perft's time)
- [ ] Magic bitboards for sliders instead of ray loops
- [ ] Shrink `Move` from 24 bytes to 2–4 (LEARNING.md exercise B)

### Measuring

- [ ] Run SPRT matches at a blitz time control such as 10+0.1 or 5+0.05
- [ ] Re-run `scripts/elo.sh` after each batch of improvements
- [ ] Re-run `scripts/calibrate_strength.sh` afterwards: skill levels are
  built on the full-strength search

## 2. NNUE

An NNUE replaces the hand-written evaluation with a small neural network
that is cheap to update move by move. The machine this was planned on has 4
CPU cores, 7 GB RAM, no usable GPU and no PyTorch, so the plan avoids all of
those and does everything in Rust with no dependencies.

- [ ] **Data:** self-play generator (`sober-chess datagen`): play games from
  random openings at a fixed node count (about 5,000 per move), record
  FEN, search score and final result. Skip positions in check and with a
  capture as best move. Target: 10–50 million positions (hours of CPU).
- [ ] **Network:** start simple, `768 → 128 → 1` (12 piece types × 64
  squares, one accumulator per side to move: "perspective" net), ReLU
  clipped to 0..1, output scaled to centipawns.
- [ ] **Trainer:** a small Rust trainer (`sober-chess train` or a separate
  crate): sparse input, Adam, target = mix of game result and search
  score, run on 4 threads. Save weights as raw quantised `i16`/`i8`.
- [ ] **Inference in the engine:** accumulators updated in `put_piece` and
  `remove_piece` (add or subtract one column of weights), evaluate = one
  dot product. Embed the network with `include_bytes!`.
- [ ] **Keep both evaluations**, switchable with a UCI option, so the
  hand-written one remains for learning and comparison.
- [ ] **Test:** SPRT against the hand-written evaluation. A first small net
  trained on our own games may lose. Then iterate: more data, data from the
  NNUE engine itself, a bigger hidden layer.
- [ ] Recalibrate skill levels afterwards (noise is added to the eval).
