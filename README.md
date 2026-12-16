# SoberChess

The sober sibling of [DrunkChess](https://github.com/anirban6996/DrunkChess): the
same move generator, but instead of playing random moves it thinks. It's an
alpha-beta engine with a small neural-network evaluation (NNUE) trained only on
its own games, written in Rust with no dependencies, and it speaks
[UCI](https://www.chessprogramming.org/UCI).

Strength: **about 2841 ± 23 on the CCRL Blitz scale** (0.2.0: 1,186 games at
2 minutes + 1 second against five engines rated on
[CCRL Blitz](https://computerchess.org.uk/ccrl/404/); an estimate, not an
official CCRL rating). A similarity test finds no sign of copying from
Stockfish. Results in [docs/ELO.md](docs/ELO.md), the methods in
[docs/ELO-METHOD.md](docs/ELO-METHOD.md) and [docs/SIMILARITY.md](docs/SIMILARITY.md),
and every game in the CC0 release
[`data-rating-v0.2.0`](https://github.com/anirban6996/SoberChess/releases/tag/data-rating-v0.2.0).

## Playing strength

In a GUI, set **Skill Level** (1–20) to play a weaker SoberChess, or turn on
**UCI_LimitStrength** and pick a **UCI_Elo**. Below level 20 the engine
searches fewer positions and adds random noise to its judgement, so it makes
the kind of mistakes a weaker player does. Each game uses different noise.

| Skill Level | 1 | 5 | 10 | 15 | 19 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elo (estimate) | ~1000 | ~1300 | ~1600 | ~1850 | ~2050 | ~2840 |

Level 20 is full strength, measured on CCRL Blitz (above). The others are
estimates from before the neural network, until `scripts/calibrate_strength.sh`
is run. How it works is in
[docs/TOOLS.md](docs/TOOLS.md#calibrating-skill-levels).

## Download

Prebuilt binaries for Linux (x86_64, static), Windows (x86_64) and macOS
(universal: Apple Silicon and Intel) are attached to each
[release](https://github.com/anirban6996/SoberChess/releases), with SHA-256
checksums. [v0.1.1](https://github.com/anirban6996/SoberChess/releases/tag/v0.1.1)
also has an Android arm64 build: copy `sober-chess` into the `DroidFish/uci`
folder on the phone, then pick it in
[DroidFish](https://github.com/peterosterlund2/droidfish) under **Manage Chess
Engines → Select Chess Engine**.

The macOS binary isn't signed, so Gatekeeper blocks it the first time. Clear
the quarantine flag once:

```sh
xattr -d com.apple.quarantine sober-chess
```

## Build and run

```sh
cargo build --release
./target/release/sober-chess          # UCI mode (what GUIs launch)
./target/release/sober-chess bench    # fixed-depth benchmark, see below
```

Add `target/release/sober-chess` as a UCI engine in
[Cute Chess](https://cutechess.com/), [Arena](http://www.playwitharena.de/),
[En Croissant](https://encroissant.org/) or any other UCI GUI.

### UCI support

| Command | Notes |
| --- | --- |
| `uci`, `isready`, `ucinewgame`, `quit` | Standard handshake |
| `setoption name Hash value <MB>` | Memory for the transposition table (positions already searched), 1–4096 MB (default 64) |
| `setoption name Skill Level value <1-20>` | Play weaker on purpose: 1 is the weakest, 20 (default) is full strength. See [Playing strength](#playing-strength) |
| `setoption name Threads value <n>` | Search threads, 1–256 (default 1). Set it to the number of physical cores for the strongest play |
| `setoption name Clear Hash` | Empty the transposition table (what earlier searches found) without starting a new game |
| `setoption name Move Overhead value <ms>` | Time kept in reserve on every move for GUI or network delay, 0–5000 ms (default 30). Raise it if the engine ever loses on time |
| `setoption name UCI_LimitStrength value true` + `setoption name UCI_Elo value <elo>` | Ask for a rating instead of a level; overrides Skill Level while on |
| `setoption name EvalFile value <path>` | The neural network (NNUE) file to evaluate with, made by `trainer/train.py`. Default `sober.nnue`, looked for in the working folder, then next to the engine; release archives include it (net v2.0, CC0: [docs/NNUE-V2.0.md](docs/NNUE-V2.0.md)). Empty, or no such file: the hand-written evaluation, about 300 Elo weaker |
| `position startpos\|fen <fen> [moves ...]` | |
| `go wtime/btime/winc/binc/movestogo` | Normal timed games |
| `go mate <n>` | Look for a mate in at most n moves (searches 2n plies) |
| `go ... searchmoves <move> <move> ...` | Only consider these moves at the root (with any other limit) |
| `go movetime <ms>`, `go depth <n>`, `go nodes <n>`, `go infinite` | |
| `stop` | Search runs on its own thread, so this answers immediately |
| `go perft <n>` | Move-generator check: node count per first move |
| `d` | Print board, FEN and hash |
| `eval` | Print the static evaluation of the current position |

## Documentation

| Document | Read it for |
| --- | --- |
| [LEARNING.md](LEARNING.md) | A guided path through the code: the architecture on one page, Rust explained for C programmers using real lines from this repo, exercises with measurable results |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | The reference: data structures and their invariants, the search algorithm, threading, testing, known limits |
| [docs/TOOLS.md](docs/TOOLS.md) | The workflow for a change, plus tests, debugging with gdb, measuring strength, CI and releases |
| [docs/ELO.md](docs/ELO.md) | Measured playing strength of each version, generated by `scripts/elo.sh` |
| [docs/ELO-METHOD.md](docs/ELO-METHOD.md) | How strength is measured, on CCRL Blitz and on Stockfish's UCI_Elo, and how far to trust each |
| [docs/NNUE-V2.1.md](docs/NNUE-V2.1.md) | Net v2.1: output buckets, how it was trained and tested |
| [docs/SIMILARITY.md](docs/SIMILARITY.md) | The similarity test: does SoberChess choose the moves another engine would? |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute: the ground rules, the checks a pull request must pass, testing strength |

## How it works

| File | What's in it |
| --- | --- |
| `src/board.rs` | 64-square board (`0` = a8, `63` = h1), FEN in/out, `make_move`, incremental Zobrist hash |
| `src/movegen.rs` | Pseudo-legal move generation, attack detection, perft |
| `src/eval.rs` | Static evaluation; **all eval tuning numbers live at the top** |
| `src/search.rs` | Iterative deepening, PVS, quiescence, move ordering; **search tuning numbers at the top** |
| `src/time.rs` | `go` parsing and time allocation; **time tuning numbers at the top** |
| `src/tt.rs` | Transposition table |
| `src/uci.rs` | Protocol loop and the search thread |
| `src/bench.rs` | `bench` command |
| `src/zobrist.rs` | Hash keys, generated at compile time |

**Search:** iterative deepening → principal variation search (alpha-beta with
zero-window probes) → quiescence search on captures and promotions. On top of
that:
- a transposition table (with mate scores stored relative to the node);
- check extension and mate-distance pruning;
- draw detection: repetition, the 50-move rule and insufficient material;
- move ordering: hash move, then MVV-LVA captures, queen promotions, two killer
  moves per ply, and finally the history heuristic.

**Evaluation** (tapered between middlegame and endgame by remaining material):
- material and piece-square tables;
- bishop pair;
- passed, doubled and isolated pawns;
- rooks on open and semi-open files;
- a mop-up term so it can actually checkmate with KQ/KR vs K.

## Tuning

Each tunable module starts with a `Tuning parameters` block of named constants:

- `eval.rs`: piece values, every piece-square table (laid out as you see the
  board from White's side), and the pawn, rook and bishop-pair bonuses.
- `search.rs`: move-ordering priorities and history limits.
- `time.rs`: how much of the clock to spend per move.

A workflow that keeps you honest:

1. Run `cargo test --release` to confirm nothing broke.
2. Run `sober-chess bench` and note the node count. It's deterministic, so a pure
   refactor or speed-up must leave it unchanged, while an eval or search change
   will move it.
3. Play the new build against the old one in a GUI or with
   [fastchess](https://github.com/Disservin/fastchess) / cutechess-cli. Hundreds
   of fast games are needed before a small Elo difference means anything.

## Tests

```sh
cargo test --release                 # ~0.3 s
cargo test --release -- --ignored    # adds a 10-game match vs a random mover
```

The suite covers:
- perft against published counts for five standard positions;
- incremental hash == recomputed hash across those move trees;
- FEN round trips;
- evaluation symmetry;
- mates in 1 and 2, being mated, mate preferred over stalemate, repetition
  detection;
- time-budget bounds;
- UCI sessions (including `stop` during `go infinite`).

## CI and releases

- **CI** (`.github/workflows/ci.yml`) runs on every push to `master` and every
  pull request, forks included: `cargo fmt --check`, clippy with warnings as
  errors, all tests (including the match against a random mover), a short
  bench. The tests also run on Windows and macOS.
- **Releases** (`.github/workflows/release.yml`) run when a `v*` tag is pushed.
  They test, build the Linux, Windows and macOS binaries, and publish
  a GitHub release with the notes from `docs/releases/v<version>.md` (plus
  GitHub's list of merged pull requests). To cut one:

  `master` only takes pull requests, so the version bump goes through one:

  ```sh
  # bump version in Cargo.toml (e.g. 0.1.2) and write docs/releases/v0.1.2.md, then:
  cargo build                  # updates Cargo.lock
  git switch -c release-v0.1.2
  git commit -am "Release v0.1.2"
  git push -u origin release-v0.1.2   # open a PR, merge it
  git switch master && git pull
  git tag -a v0.1.2 -m "SoberChess 0.1.2" && git push origin v0.1.2
  ```

  The workflow refuses to publish if the tag doesn't match the `Cargo.toml`
  version.

## Ideas for next steps

The working plan, including NNUE, is in [TODO.md](TODO.md). Roughly in order
of strength gained per effort:
- null-move pruning;
- late move reductions;
- aspiration windows;
- a better transposition-table replacement scheme;
- static exchange evaluation for capture ordering and pruning;
- king safety and mobility in the eval;
- make/unmake instead of copying the board for every move, and magic
  bitboards for sliders (raw speed; currently around 1.2M nodes/s).

## Authorship

Written largely by Claude Code, with direction, testing and review by
@anirban6996. The engine's first version (board, move generation) was
@anirban6996's own C++; commits Claude helped with carry a `Co-Authored-By: Claude` line.

No other engine's code, network or training data was knowingly copied. Every
constant carries an `origin:` tag saying where its value came from
([docs/ORIGINS.md](docs/ORIGINS.md)); the few taken from published work (such
as Fruit's game-phase weights) are tagged `copied`, so they can be tuned away.
The NNUE (in progress) starts from random weights and trains only on
SoberChess's own self-play games. Stockfish is used only as an opponent and
referee for testing, never as a source.

## License

[GPL-3.0-or-later](LICENSE)
