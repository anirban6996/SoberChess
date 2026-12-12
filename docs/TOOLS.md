# Tools and workflow

Everything you run while working on SoberChess, and the order to run it in.

## The loop for any change

```sh
git switch -c my-change              # experiment on a branch
# …edit…
cargo fmt                            # format (CI rejects unformatted code)
cargo clippy --all-targets           # lints (CI treats warnings as errors)
cargo test --release                 # all unit tests
cargo run --release -- bench 5       # read the node count
```

Then decide what kind of change it was:

| Change | bench 5 node count | Then |
| --- | --- | --- |
| Refactor, rename, speed-up, docs | must stay **58,803** | commit |
| Search or evaluation change | will change | prove it's stronger (below), then commit with the new count in the message |
| Move generation | will usually stay the same | the perft tests and `scripts/perft_vs_stockfish.py` must pass |

The node count is deterministic: same code, same count, on any machine. If
a refactor changes it, the refactor changed behaviour.

## Build and run

```sh
cargo build --release                # optimised: target/release/sober-chess
cargo build                          # debug: target/debug/sober-chess (slow, for debuggers)
./target/release/sober-chess         # UCI mode: type commands, see below
./target/release/sober-chess bench 6 # benchmark at another depth
```

Talking UCI by hand is the quickest way to poke the engine:

```
uci
position startpos moves e2e4 e7e5
d                       # print the board, FEN and hash
eval                    # static evaluation
go depth 8              # search; prints info lines, then bestmove
go perft 4              # move-generator check, split by first move
quit
```

You can also pipe a script in: `printf 'position startpos\ngo depth 6\n' | ./target/release/sober-chess`.

## Tests

```sh
cargo test --release                       # everything (~1 s)
cargo test --release perft                 # tests whose name contains "perft"
cargo test --release -- --nocapture        # show println! output
cargo test --release -- --ignored          # the slow match against a random mover
```

Tests live at the bottom of each file in `mod tests`. When you fix a bug,
add the position that showed it as a test first, so the bug can't come back.

**Checking the rules against Stockfish.** `scripts/perft_vs_stockfish.py`
runs `go perft` in both engines on 25 positions chosen for rule edge cases
(en passant that would expose the king, castling through check, promotions,
stalemate...) and on random positions, and compares the counts move by move.
On a mismatch it walks down the tree and prints the exact position and the
move one engine allows and the other doesn't.

```sh
scripts/perft_vs_stockfish.py                      # 25 tricky + 300 random positions, a few seconds
scripts/perft_vs_stockfish.py --random 5000        # more random positions
scripts/perft_vs_stockfish.py --depth 4 --seed 9   # deeper, different positions
```

Run it after any change to `board.rs` or `movegen.rs`. It needs Stockfish
(`SF=/path/to/stockfish` if it isn't on PATH).

**Debug builds check the board at every search node.** `cargo test` without
`--release` turns on `Board::assert_consistent` in both search functions: the
hash must equal a full recompute, the bitboards must match the grid, and each
side must have one king. A make/unmake mistake fails right where it happens.
CI runs the tests both ways.

**Test positions.** `scripts/positions.py` runs the engine on a file of
positions with known best moves and fails if it plays anything else.
`tests/positions/anti_engine.txt` holds positions aimed at engine weak spots
(zugzwang that fools null-move pruning, stalemate traps both ways, the
50-move rule, back-rank defence) and blunders found in real games. Every
answer there was checked with Stockfish first.

```sh
scripts/positions.py tests/positions/anti_engine.txt               # 1 s a position
scripts/positions.py tests/positions/anti_engine.txt --movetime 200
scripts/positions.py FILE --option EvalFile=data/nnue.bin          # with a network
```

**Crashes, time losses and blunders in played games.** `scripts/health.py`
reads the PGNs from `elo.sh` and `sprt.sh` runs. It lists every game that
didn't end normally (time forfeit, illegal move, crash, stall) and warning
lines in the logs, then has Stockfish evaluate every position of the newest
games and lists SoberChess moves that dropped the evaluation by 200 cp or
more. The list, with positions, goes to `.elo/health/<time>.txt`; good ones
become test positions.

```sh
scripts/health.py --problems-only            # all games, no Stockfish, seconds
scripts/health.py                            # + blunders in the newest 20 games of each run
scripts/health.py --games 100 --nodes 500000 .elo/runs/<run>/sf2100.pgn
```

## Debugging

**gdb in a terminal** (`rust-gdb` adds Rust pretty-printers). Write the
engine's input to a file first; `target/` is ignored by git:

```sh
cargo build
printf 'position startpos moves e2e4\ngo depth 4\n' > target/search.in
rust-gdb target/debug/sober-chess
```

```
(gdb) break sober_chess::search::Searcher::negamax
(gdb) run < target/search.in
(gdb) bt                    # call stack
(gdb) info locals
(gdb) p *board              # follow a reference
(gdb) info threads
(gdb) thread 1              # switch to the UCI thread
(gdb) info frame            # "frame at" minus $sp is this frame's size
(gdb) p $sp
(gdb) finish                # run to the end of this function
(gdb) condition 1 ply == 6  # make breakpoint 1 conditional
```

Use the debug build: in release builds, variables are optimised away and
lines run out of order. Any editor with a gdb or LLDB debugger can do the
same: point it at `target/debug/sober-chess` with `target/search.in` as
standard input.

## Measuring strength

**Against Stockfish (absolute rating, kept as history).** `scripts/elo.sh`
plays SoberChess against Stockfish limited to a few Elo levels, fits one
rating with an error bar, and records the run in the repo:

```sh
NOTE="null-move pruning" scripts/elo.sh          # 300 games at 120+1 (the default), hours: run it on the test machine
TC=10+0.1 scripts/elo.sh                          # a quick look, about 35 minutes on 4 cores; not on Stockfish's scale
LEVELS="2000 2200 2400" ROUNDS=100 scripts/elo.sh
RUN=<run-id> scripts/elo.sh                       # add games to an existing run
scripts/elo.sh --report [run-id]                  # re-fit a run (default: the latest)
scripts/elo.sh --history                          # rebuild docs/ELO.md
```

Each run's games, logs and settings go in `.elo/runs/<date>-<time>-<commit>/`,
which isn't committed. A finished run's summary is copied to
`docs/elo/<run-id>.json`, and **[docs/ELO.md](ELO.md)** is rebuilt from all of
them: a table and a chart of rating by commit, plus per-opponent results.
Commit those two to keep the result.

A run started with uncommitted changes under `src/` is marked *uncommitted
changes*, because its commit doesn't describe the code that played. Commit
first if you want the history to be exact.

Choose `LEVELS` around the last rating, so SoberChess scores 25–75% at each.

**Against your previous version (did my change help?).** Much more sensitive
than measuring against Stockfish. `scripts/sprt.sh` builds an earlier version
in a temporary git worktree, builds your working tree (uncommitted changes
included) and plays them against each other until the result is clear:

```sh
scripts/sprt.sh                      # working tree vs master (vs HEAD when on master)
scripts/sprt.sh 3fafb54              # vs any commit, branch or tag
scripts/sprt.sh --nonreg             # for refactors that shouldn't change play
RUN=<run-id> scripts/sprt.sh         # resume a run stopped with Ctrl-C
TC=10+0.1 CONCURRENCY=3 scripts/sprt.sh   # settings: TC, HASH, CONCURRENCY, ROUNDS, ELO0, ELO1
```

SPRT (sequential probability ratio test) stops once the result is clear:

- **H1 accepted:** the change passes. Exit status 0.
- **H0 accepted:** it fails. Exit status 1.

There are two modes. Their bounds, in normalized Elo, are common choices, not
derived:

| Mode | Bounds | H1 means | Use for |
|---|---|---|---|
| gain (default) | `[0, 5]` | the change gains Elo | search, evaluation, time management |
| `--nonreg` | `[-5, 0]` | the change loses at most a few Elo | speed work, refactors |

Before playing, the script runs `bench` on both engines and prints the node
counts. **The same count means the search is unchanged**: a refactor that
keeps it only changed speed, which is what `--nonreg` then checks. A
different count from a "pure refactor" means a bug.

A small change can take thousands of games, hours at the default 8+0.08.
Each run is kept in `.elo/sprt/<date>-<time>-<base>-vs-<new>/` with both
engine binaries (copied, so rebuilding during a match changes nothing), the
games and the full fastchess log.

### Calibrating skill levels

`Skill Level` needs a rating attached to each level, so that `UCI_Elo 1500`
really plays like a 1500. `scripts/calibrate_strength.sh` measures them:

```sh
scripts/calibrate_strength.sh                     # 600 games, about an hour on 4 cores
scripts/calibrate_strength.sh --fit               # re-fit from games already played
PAIRS="L10:SF1600 L15:SF1900" ROUNDS=50 scripts/calibrate_strength.sh   # more games for some levels
```

Stockfish can't be set below 1320, but level 1 is weaker than that. So levels
also play each other (L1 vs L5, L5 vs L10), and `scripts/strength_fit.py` fits
every player's rating at once, with each Stockfish pinned to its `UCI_Elo`.
Level 1 gets its rating through the chain L1 → L5 → Stockfish 1320. The fit
prints an `ELO_BY_LEVEL` table to paste into `src/strength.rs`. Games are kept
in `.elo/strength/`.

Recalibrate after any change that makes the engine stronger or weaker,
because the levels are built on top of the full-strength search.

## CI and releases

- **CI** (`.github/workflows/ci.yml`) runs on every push to master and every
  pull request:
  - formatting, Clippy, the tests (including the random-mover match) and
    `bench 5`;
  - and the tests and bench again on Windows and macOS (not required to merge).

  `master` accepts only pull requests whose `check` job passes.
- **Releases** (`.github/workflows/release.yml`) run when a version tag is
  pushed:
  1. Bump `version` in `Cargo.toml` and write the release notes in
     `docs/releases/v<version>.md`, in a pull request, and merge it.
  2. On the updated `master`: `git tag -a v0.1.2 -m "SoberChess 0.1.2" && git push origin v0.1.2`

  The workflow builds Linux, Windows and macOS binaries and publishes them
  with checksums and those notes. The tag must match the `Cargo.toml` version.

## Tuning the hand-written evaluation

```sh
sober-chess tune <data-file> <out-file> [epochs=20] [threads=1] [every=1] [result=0.25]
```

Learns the weights in `src/weights.rs` from `datagen` positions, starting at
zero. `every=6` uses one position in six (about 2 GB of memory for 4 million
positions); `result` is the game result's share of the target, the rest being
the search score. Stop adding epochs when the validation error stops falling.

The current weights came from the `data-nnue-v2.0` data:

```sh
sober-chess tune selfplay-nnue-300k.txt src/weights.rs epochs=50 every=6
```

The evaluation's terms and their order are in `layout!` in `src/eval.rs`.
After adding or removing one, `weights.rs` has the wrong length and won't
compile. Fill it with zeros, build, tune, and rebuild:

```rust
pub const WEIGHTS: [Pair; NUM_WEIGHTS] = [[0, 0]; NUM_WEIGHTS];
```

Like any change to play, new weights need an SPRT. Run it without a network
(`EvalFile` empty), or the evaluation isn't used at all.
