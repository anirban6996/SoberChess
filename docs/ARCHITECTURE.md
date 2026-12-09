# Architecture

How SoberChess is built, the rules each part relies on, and why it's done
this way. For a guided path through the code, start with
[LEARNING.md](../LEARNING.md); this document is the reference.

## Map

| File | Lines | Owns | Depends on |
| --- | ---: | --- | --- |
| `main.rs` | 37 | Command-line entry: UCI mode or `bench` | `uci`, `bench` |
| `uci.rs` | 408 | Protocol loop, the `Engine` state, the search thread | everything below |
| `bench.rs` | 51 | Fixed-depth benchmark over 8 positions | `search` |
| `time.rs` | 150 | Parsing `go`, turning a clock into time limits | `piece` |
| `search.rs` | 675 | Iterative deepening, PVS, quiescence, move ordering | `movegen`, `eval`, `tt`, `time` |
| `tt.rs` | 87 | Transposition table | `moves` |
| `eval.rs` | 439 | Static evaluation and its tuning tables | `board` |
| `movegen.rs` | 426 | Move generation, attack detection, legality, perft | `board` |
| `board.rs` | 380 | Board state, FEN, `make_move`, hashing | `piece`, `moves`, `zobrist` |
| `zobrist.rs` | 57 | Random hash keys, generated at compile time | nothing |
| `moves.rs` | 53 | `Move` and `MoveFlag` | `board` (square names) |
| `piece.rs` | 95 | `Color`, `PieceType`, `Piece` | nothing |

Dependencies only point down the table, apart from `moves.rs` using
`board::square_name` to print moves. There is no global mutable state.

The release profile uses `lto = true`, `codegen-units = 1` and `strip = true`
(`Cargo.toml`). These give a smaller, faster binary at the cost of slower
release builds.

## Board representation (`board.rs`)

```rust
pub struct Board {                          // 200 bytes
    pub grid: [Option<Piece>; 64],          // 128 bytes: 2 per square
    pub side: Color,
    pub castling: CastlingRights,           // four bools
    pub en_passant: Option<usize>,          // square a pawn may capture onto
    pub halfmove_clock: u32,                // for the 50-move rule
    pub fullmove_number: u32,
    pub hash: u64,                          // Zobrist hash, kept current
    king_squares: [Option<usize>; 2],       // cache, indexed by Color::index()
}
```

**Squares.** Squares are numbered 0..64 in reading order from White's side:
0 = a8, 7 = h8, 56 = a1, 63 = h1. So `row = sq / 8` (row 0 is rank 8),
`file = sq % 8`, and the rank is `8 - row`. Piece-square tables in `eval.rs`
are written in this same layout, so they look like the board.

This is a *mailbox* board: an array lookup per square. Most strong engines
use *bitboards* instead, one 64-bit integer per piece type with one bit per
square. Bitboards are faster but harder to read; the mailbox keeps the code
approachable.

**Invariants.** `make_move` must keep all of these true:

1. `hash == compute_hash()`. The hash is updated by XOR as pieces and rights
   change, not recomputed.
2. `king_squares[c]` is the square of color `c`'s king.
3. `en_passant` is `Some` only immediately after a double pawn push.
4. `castling` loses a right as soon as its king or rook moves or is captured
   (`CastlingRights::update_for_square`).

`make_move` does **not** check legality: it trusts its caller.

## Moves and legality (`moves.rs`, `movegen.rs`)

```rust
pub struct Move { pub from: usize, pub to: usize, pub flag: MoveFlag }  // 24 bytes
pub enum MoveFlag { Quiet, Capture, DoublePawnPush, EnPassant,
                    KingsideCastle, QueensideCastle, Promotion(PieceType) }
```

Move generation has two stages:

1. **Pseudo-legal moves.** `generate_pseudo_legal_moves` walks the grid and
   asks each piece of the side to move for its moves. The moves follow piece
   rules but may leave the mover's own king in check.
   - Sliding pieces (bishop, rook, queen) follow direction offsets, stopping
     at the first piece in the way.
   - Knights and kings use fixed offsets.
   - Movement uses `step(square, (file_delta, row_delta))`, which returns
     `None` when the move would leave the board. Working in (file, row)
     coordinates means a ray can never wrap from the h-file to the a-file.
2. **Legality.** `try_move` clones the board, plays the move, and rejects it
   if `in_check(&next, mover)`. `legal_moves` keeps the ones that pass.

Copying a 200-byte board per move is simple and cheap enough. The search
calls `try_move` itself, so it never generates a separate legal-move list.

`is_square_attacked(board, sq, by)` looks *outward from the target square*:
along rook and bishop lines for sliders, at knight and king offsets, and at
the two squares an enemy pawn would attack from. That's cheaper than
generating every enemy move.

**Perft** (`perft`, and `go perft N` in UCI) counts the leaves of the legal
move tree. The known counts for standard positions (20, 400, 8,902,
197,281 … from the start) are the main correctness check for this whole
layer. The tests in `movegen.rs` check several such positions.

## Hashing (`zobrist.rs`, `tt.rs`)

Each of the following has a random 64-bit key:
- every (piece, square) pair: 12 × 64;
- each of the 16 castling-rights combinations;
- each en-passant file;
- side to move.

A position's hash is the XOR of the keys that apply to it. XOR undoes itself,
so `make_move` updates the hash by XOR-ing out what changed and XOR-ing in the
new state.

The keys come from SplitMix64 inside a `const` block, so the compiler
generates them; every build and every run has the same keys. That's what
makes `bench` node counts reproducible.

> `KEYS` is a `const`, which means every use is conceptually a fresh copy of
> the 6,344-byte table. Release builds optimise that away; debug builds
> really do copy it onto the stack. A `static` would hold one copy. See
> exercise A in LEARNING.md.

The **transposition table** is `Vec<Option<Entry>>` with a power-of-two
length, indexed by `hash & (len - 1)`. Each `Entry` (48 bytes) stores:
- the full key, to detect collisions;
- the best move;
- the score;
- the depth searched;
- a bound type: exact, lower or upper.

The replacement scheme is *always replace*, except that an existing best move
is kept when the new result has none. Its size comes from the UCI `Hash`
option (default 64 MB).

## Evaluation (`eval.rs`)

`evaluate(board) -> i32` returns centipawns **from the side to move's
point of view**: positive means the side to move is better. That's what
negamax needs.

The evaluation is *tapered*. Every term has a middlegame (MG) and an endgame
(EG) value, summed separately for each side. A game phase (0..24, counted
from the non-pawn material left) blends the two:

```
score = (mg × phase + eg × (24 − phase)) / 24
```

The terms are:
- material;
- piece-square tables;
- doubled, isolated and passed pawns;
- rooks on open and semi-open files;
- the bishop pair;
- in pawnless endings, a *mop-up* bonus that drives the losing king to the
  edge.

All tuning numbers are constants at the top of the file.

Two invariants are tested:
- the starting position scores 0;
- a position and its colour-mirrored twin score the same for the side to move.

## Search (`search.rs`)

```
Searcher::search                iterative deepening: depth 1, 2, 3, … until a limit
  └─ negamax(depth, α, β, ply)  principal variation search (PVS)
       ├─ draw check, mate-distance pruning, TT probe (may return at once)
       ├─ check extension: in check → depth + 1
       ├─ depth ≤ 0 → quiescence
       ├─ moves ordered, then for each legal move:
       │     first move: full window      −negamax(depth−1, −β, −α)
       │     later moves: zero window     −negamax(depth−1, −α−1, −α)
       │                  re-search with the full window if it beats α
       │     score ≥ β → cutoff; record killer and history for quiet moves
       ├─ no legal moves → checkmate (−MATE + ply) or stalemate (0)
       └─ store the result in the TT with its bound type
quiescence(α, β, ply)           captures and promotions only (all moves when in check)
  └─ "stand pat" on the static evaluation, then search captures until quiet
```

The design decisions behind this:

- **Negamax.** One function serves both sides, because a score for one side
  is the negative of the score for the other. Every recursive call negates
  the result and swaps and negates the window.
- **Iterative deepening.** It looks wasteful but pays for itself: each
  iteration leaves the best move in the TT, so the next iteration searches it
  first and cuts off sooner. It also means there's always a best move ready
  when time runs out.
- **Move ordering** (`order_score`). Highest first:
  1. the TT move (1,000,000);
  2. captures, most valuable victim first (100,000 + 10 × victim − attacker);
  3. queen promotions (90,000);
  4. two killer moves per ply (80,000 and 79,000);
  5. quiet moves by history score.

  Under-promotions come last. `pick_next` is a lazy selection sort, since a
  cutoff often comes before the list is used up.
- **Mate scores** are `MATE − plies to mate`, so shorter mates score higher.
  In the TT they're stored relative to the node rather than the root
  (`score_to_tt` and `score_from_tt`), so a mate found at one depth stays
  correct when the same position turns up at another.
- **Draws.** `path` holds the hashes of every position from the start of the
  game to the current node. A repeated hash is scored as a draw. Only
  positions since the last irreversible move (the halfmove clock), with the
  same side to move, are checked.
- **The principal variation** is kept in a triangular table: `pv[ply]` is
  the best line from `ply` down.
- **Stopping.** Every 2,048 nodes the search checks the hard time limit and
  the stop flag. Once stopped, every frame returns 0 and the result is
  discarded, apart from the best move found so far.

## Time management (`time.rs`)

`plan(limits, side)` produces two limits:

- **soft:** don't start another iteration after this.
- **hard:** abort the current one.

From a clock: `soft = remaining / moves_to_go + ¾ × increment`,
`hard = 3 × soft`, both capped at half of the remaining time. 30 ms is always
kept back for latency. `movetime` uses its value for both limits. `depth`,
`nodes` and `infinite` set no time limit.

## Concurrency (`uci.rs`)

Two threads:

| Thread | Runs | Owns |
| --- | --- | --- |
| main | `run()`: reads stdin, `Engine::handle` per line | `Engine`, `Position` |
| search | `Searcher::search`, then prints `bestmove` | the `Searcher`, while searching |

- **Handing over the searcher.** `Engine.searcher` is an
  `Option<Searcher>`. `start_search` moves it out (`take()`) into the
  thread's closure, and the thread returns it from `join()` when it ends.
  Only one thread can own the searcher, so it needs no lock.
- **Stopping.** `stop: Arc<AtomicBool>` is shared by both threads. The main
  thread sets it on `stop`, `quit` or a new command. The search reads it
  every 2,048 nodes. `Relaxed` ordering is enough: the flag carries no other
  data, and `join()` synchronises afterwards.
- **Output.** `Output = Arc<Mutex<dyn Write + Send>>`. Both threads print
  through `send()`, which locks it, so lines never interleave. In tests the
  writer is an in-memory buffer, which makes UCI sessions testable.
- **Stack.** The search thread is created with a 64 MB stack
  (`SEARCH_THREAD_STACK`), so deep recursion is safe even in debug builds,
  where `negamax_node` frames are about 1.6 KB.
- **End of input.** At end of input, `finish()` waits for a normal search to
  complete, or stops an infinite one. That's why piped scripts such as
  `echo "go depth 6" | sober-chess` still print `bestmove`.

## Lab build (`lab/`, `#[cfg(sober_lab)]`)

`search.rs` and `eval.rs` contain `lab!(…)` hook lines. A `lab!` macro
expands to a call into `crate::trace` only when the `sober_lab` cfg is set.
Only `lab/build.rs` sets it, so the engine itself compiles them to nothing.
`bench` node counts are identical with and without the hooks.

`lab/` includes the engine's files through `#[path]` and compiles them to
WebAssembly. See [lab/README.md](../lab/README.md).

## Testing

| Check | Catches | Run |
| --- | --- | --- |
| Unit tests in each file | Regressions in one module: FEN round trips, perft counts for 5 standard positions, the hash after every move against a recompute, mates found, evaluation symmetry, time budgets, UCI sessions | `cargo test --release` |
| Random-mover match (ignored by default) | A search that loses to random play | `cargo test --release -- --ignored` |
| `bench 5` node count: **1,230,287** | Any change to search behaviour. Refactors and speed-ups must leave it unchanged | `cargo run --release -- bench 5` |
| CI | Formatting, Clippy (`-D warnings`), tests, the lab build | every push and pull request |
| Games against Stockfish or an older version | Playing strength | `scripts/elo.sh`, [TOOLS.md](TOOLS.md) |

## Known limits

These are known, not bugs; each one is a good project:

- **No pruning beyond α-β.** There's no null-move pruning, late move
  reductions, futility pruning or aspiration windows. These are the biggest
  strength gains available.
- **One search thread.**
- **`Move` is 24 bytes and `Entry` is 48.** Both could be much smaller,
  which would fit more TT entries into each megabyte.
- **The TT always replaces.** A depth-preferred or bucketed scheme keeps
  valuable entries longer.
- **The evaluation is hand-tuned.** It has no king safety or mobility, and
  its weights have never been tuned automatically.
