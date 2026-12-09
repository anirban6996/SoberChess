# SoberChess Lab

The engine's own `src/` compiled to WebAssembly, with tracing hooks switched
on, and a web page that shows what it's doing:

- **Evaluate:** every term of the static evaluation for the position on the
  board, the worked middlegame/endgame blend, and each piece's score drawn on
  its square.
- **Search tree:** a search at depth 1–8, recorded node by node. Click
  through it and see, for every node:
  - its α/β window and score;
  - why each move was ordered where it was;
  - whether it was searched with a full window, a zero window or re-searched;
  - where cutoffs happened.
- **Move generator:** perft with a per-move split, checked against known counts.
- **Code map:** the path of a `go` command through the source files.

```sh
lab/build.sh            # build lab/www/sober_lab.wasm
lab/build.sh serve      # build and serve on http://localhost:8000
```

It needs the `wasm32-unknown-unknown` target; `build.sh` installs it if it's
missing. The page has to be served over HTTP: opening `index.html` as a file
can't load the `.wasm`.

## How it's put together

```
lab/
  build.rs           sets cfg(sober_lab) for everything this crate compiles
  .cargo/config.toml target wasm32-unknown-unknown, 8 MB stack
  src/lib.rs         #[path]-includes ../src/*.rs; exports the API below
  src/trace.rs       receives the engine's lab!() hooks, records tree and eval
  src/clock.rs       Instant replacement: std's panics on this target
  www/index.html     the page
```

- **No changes to the engine binary.** `src/search.rs` and `src/eval.rs`
  call `lab!(hook(...))`. That macro expands to `crate::trace::hook(...)`
  under `#[cfg(sober_lab)]` and to nothing otherwise, so `cargo build` of
  the engine never sees the hooks. `bench` node counts prove it.
- **No JS glue library.** The module exports `alloc`, `dealloc`, `call` and
  `result_ptr`. The page writes a command string into wasm memory, calls
  `call`, and reads back a JSON reply. Commands:

  | Command | Reply |
  | --- | --- |
  | `position startpos\|fen <fen> [moves …]` | game state: FEN, legal moves with SAN, status |
  | `move <uci>`, `undo`, `state` | game state |
  | `eval [<fen>]` | every evaluation term, phase, MG/EG totals, final score |
  | `search <depth>` | per-iteration reports, plus tree roots |
  | `children <id>`, `node <id>` | parts of the recorded tree |
  | `perft <depth>` | per-move counts, total, time |

- **Tree recording.** Hooks arrive in call order (`iteration`, then `edge`
  before each recursive call, then `enter`/`exit` around every node), so
  `trace.rs` builds the tree in preorder with a stack. A main-search node at
  depth 0 that hands over to quiescence is merged into one node. Recording
  stops at 400,000 nodes; the search itself always finishes.
- **Matching the engine.** The lab uses the engine's default 64 MB hash, so
  its node counts equal `go depth N` in UCI. The tree counts each position
  once, while the engine counts a depth-0 node twice (once in negamax, once
  in quiescence), so the tree can be smaller than the reported node count.

## Adding a hook

1. Write the receiver in `src/trace.rs` (a plain `pub fn`).
2. Call it from the engine with `lab!(your_fn(args))`. Only use values that
   already exist there, so the engine build doesn't get unused-variable
   warnings.
3. Expose the data through a command in `src/lib.rs`, and draw it in
   `www/index.html`.
4. Check that the engine is unchanged: `cargo run --release -- bench 5` must
   print 1,281,958 nodes.
