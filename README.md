# SoberChess

The sober sibling of [DrunkChess](https://github.com/anirban6996/DrunkChess): the
same move generator, but instead of playing random moves it thinks. It's a
classic alpha-beta engine with a hand-tunable evaluation, written in Rust with no
dependencies, and it speaks [UCI](https://www.chessprogramming.org/UCI).

## Download

Prebuilt binaries for Linux (x86_64, static), Windows (x86_64) and macOS
(universal: Apple Silicon and Intel) are attached to each
[release](https://github.com/anirban6996/SoberChess/releases), with SHA-256
checksums.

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
| `setoption name Hash value <MB>` | Transposition table size, 1–4096 MB (default 64) |
| `position startpos\|fen <fen> [moves ...]` | |
| `go wtime/btime/winc/binc/movestogo` | Normal timed games |
| `go movetime <ms>`, `go depth <n>`, `go nodes <n>`, `go infinite` | |
| `stop` | Search runs on its own thread, so this answers immediately |
| `go perft <n>` | Move-generator check: node count per first move |
| `d` | Print board, FEN and hash |
| `eval` | Print the static evaluation of the current position |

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
  pull request: `cargo fmt --check`, clippy with warnings as errors, all tests
  (including the match against a random mover), and a short bench. It runs on
  Linux only to save Actions minutes.
- **Releases** (`.github/workflows/release.yml`) run when a `v*` tag is pushed.
  They test, build the three binaries, and publish a GitHub release with
  generated notes. To cut one:

  ```sh
  # bump version in Cargo.toml (e.g. 0.2.0), then:
  cargo build                  # updates Cargo.lock
  git commit -am "Release v0.2.0"
  git tag v0.2.0
  git push origin master v0.2.0
  ```

  The workflow refuses to publish if the tag doesn't match the `Cargo.toml`
  version.

## Ideas for next steps

Roughly in order of strength gained per effort:
- null-move pruning;
- late move reductions;
- aspiration windows;
- a better transposition-table replacement scheme;
- static exchange evaluation for capture ordering and pruning;
- king safety and mobility in the eval;
- bitboards for raw speed (currently around 1M nodes/s).

## License

[GPL-3.0-or-later](LICENSE)
