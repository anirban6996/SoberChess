# Architecture

How SoberChess is built, the rules each part relies on, and why it's done
this way. For a guided path through the code, start with
[LEARNING.md](../LEARNING.md); this document is the reference.

## Map

| File | Lines | Owns | Depends on |
| --- | ---: | --- | --- |
| `main.rs` | 37 | Command-line entry: UCI mode or `bench` | `uci`, `bench` |
| `uci.rs` | 619 | Protocol loop, the `Engine` state, the search threads | everything below |
| `bench.rs` | 51 | Fixed-depth benchmark over 8 positions | `search` |
| `time.rs` | 150 | Parsing `go`, turning a clock into time limits | `piece` |
| `search.rs` | 716 | Iterative deepening, PVS, quiescence, move ordering | `movegen`, `nnue`, `tt`, `time`, `strength` |
| `strength.rs` | 149 | Skill levels: node caps and evaluation noise | nothing |
| `tt.rs` | 274 | Transposition table, shared by all search threads without a lock | `moves`, `piece` |
| `nnue.rs` | 650 | The evaluation: a neural network updated move by move; the built-in net | `board`, `piece` |
| `movegen.rs` | 389 | Move generation, attack detection, legality, perft | `board`, `bitboard` |
| `board.rs` | 412 | Board state, FEN, `make_move`, hashing | `piece`, `moves`, `zobrist`, `bitboard` |
| `bitboard.rs` | 254 | Square sets as `u64`, attack tables built at compile time | `piece` (tests only) |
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
pub struct Board {                          // 280 bytes
    pub grid: [Option<Piece>; 64],          // 128 bytes: 2 per square
    pub pieces: [[Bitboard; 6]; 2],         // 96 bytes: one u64 per (color, kind)
    pub colors: [Bitboard; 2],              // every piece of each color
    pub side: Color,
    pub castling: CastlingRights,           // four bools
    pub en_passant: Option<usize>,          // square a pawn may capture onto
    pub halfmove_clock: u32,                // for the 50-move rule
    pub fullmove_number: u32,
    pub hash: u64,                          // Zobrist hash, kept current
}
```

**Squares.** Squares are numbered 0..64 in reading order from White's side:
0 = a8, 7 = h8, 56 = a1, 63 = h1. So `row = sq / 8` (row 0 is rank 8),
`file = sq % 8`, and the rank is `8 - row`.

Pieces are stored twice, because each shape answers a different question fast:

- **`grid`**, a *mailbox*: "what is on e4?" is one array lookup.
- **Bitboards**, in `pieces` and `colors`: one `u64` per set of squares, bit
  `n` for square `n`. "Where are White's knights?" is one integer, "which
  squares are empty?" is `!board.occupied()`, and "is any enemy knight
  attacking e4?" is one AND with a precomputed table. See `bitboard.rs`.

Keeping both costs some memory (the board went from 200 to 280 bytes) and one
rule: they must never disagree. Only `put_piece` and `remove_piece` change
them, and those update the grid, both bitboards and the hash together.

**Invariants.** `make_move` must keep all of these true:

1. `hash == compute_hash()`. The hash is updated by XOR as pieces and rights
   change, not recomputed.
2. `grid`, `pieces` and `colors` describe the same position (test:
   `bitboards_match_grid`). The king's square is read from its bitboard.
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

1. **Pseudo-legal moves.** `generate_pseudo_legal_moves` loops over the
   side to move's bitboard for each piece type. The moves follow piece rules
   but may leave the mover's own king in check.
   - A piece's targets are its attack set minus its own side's pieces:
     `attacks(from, occupied) & !own`. A target holding an enemy piece makes
     the move a capture.
   - Knights and kings look their attack set up in a table
     (`KNIGHT_ATTACKS[sq]`, `KING_ATTACKS[sq]`), computed by the compiler.
   - Sliders (bishop, rook, queen) use *rays*: for each direction, the
     squares out to the edge. `ray_attacks` finds the nearest piece on the
     ray with one bit scan (`trailing_zeros` or `leading_zeros`) and cuts the
     ray off behind it. The tables are built in (file, row) coordinates, so a
     ray can never wrap from the h-file to the a-file.
   - Pawns check the square ahead in the empty-squares set, and capture with
     `PAWN_ATTACKS[color][sq] & enemy`.
2. **Legality.** `try_move` clones the board, plays the move, and rejects it
   if `in_check(&next, mover)`. `legal_moves` keeps the ones that pass.

Copying a 280-byte board per move is simple and safe, but it was the largest
cost in perft. `Board::make` plays a move in place and returns an `Undo` (the
captured piece, castling rights, en passant square, half-move clock and hash:
what the move alone doesn't tell you), and `Board::unmake` restores the board
exactly. `go perft` uses it and runs about twice as fast as `go perft-copy`
(about 19.9M vs 9.4–10.7M nodes/s on the Kiwipete position, depth 5). The
search still copies; moving it to make/unmake is the next step. The search
calls `try_move` itself, so it never generates a separate legal-move list.

`attackers(board, sq, by)` works *backwards from the target square*: a
knight standing on `sq` would attack exactly the squares an enemy knight
attacks `sq` from, and the same holds for every piece. So it's five lookups
ANDed with the enemy's bitboards, with no move generation at all.
`is_square_attacked` checks that the result isn't empty.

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

The **transposition table** is an array of 16-byte slots with a power-of-two
length, indexed by `hash & (len - 1)`. Each entry stores:
- the best move, packed into 16 bits (from, to, and the kind of move);
- the score (16 bits) and the depth searched (8 bits);
- a bound type: exact, lower or upper.

All of that fits in one `u64`, `data`. The slot's other `u64`, `check`, holds
`key ^ data`. Every search thread shares the table without a lock: a reader
accepts a slot only if `check ^ data` gives back its key, so a slot that
another thread was halfway through writing just reads as empty. That's the
"lockless hashing" trick of Hyatt and Mann, done with `AtomicU64` and
`Relaxed` loads and stores, so it stays safe Rust.

The replacement scheme is *always replace*, except that an existing best move
is kept when the new result has none. Its size comes from the UCI `Hash`
option (default 64 MB).

## Evaluation (`nnue.rs`)

The evaluation is a small neural network, an NNUE: 768 inputs (piece kind ×
colour × square) per point of view, two hidden layers of 128 values (ours and
theirs), clipped ReLU, one output in centipawns **from the side to move's
point of view**, which is what negamax needs.

The first layer is a sum of one weight column per piece on the board. The
search keeps that sum (the *accumulator*) for every ply and, after a move,
adds and subtracts only the columns that changed (`Searcher::update_accumulators`).
Debug builds check every incremental update against a fresh sum.

The default net, v2.0, is compiled into the binary (`nets/`,
`Network::built_in`), so the engine never runs without one. `EvalFile` loads
another file; the format is in `Network::to_bytes`. How the nets are trained
is in `trainer/` and docs/NNUE-V2.0.md.

Two invariants are tested:
- the incremental accumulators equal a fresh sum, for every SIMD variant;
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

Two threads, plus helpers when the `Threads` option is above 1:

| Thread | Runs | Owns |
| --- | --- | --- |
| main | `run()`: reads stdin, `Engine::handle` per line | `Engine`, `Position` |
| search | `Searcher::search`, then prints `bestmove` | the searchers, while searching |
| search helpers | `Searcher::search` with no limits, until told to stop | one helper searcher each |

- **Handing over the searchers.** `Engine.searchers` is an
  `Option<Vec<Searcher>>`. `start_search` moves it out (`take()`) into the
  search thread's closure, and the thread returns it from `join()` when it
  ends. Only one thread can own them, so they need no lock.
- **Lazy SMP.** With `Threads` above 1, the search thread starts the helpers
  as *scoped* threads (`thread::scope`), so they can borrow the board and
  their own searcher without `Arc`. Every helper searches the same position;
  all of them share the transposition table (an `Arc`), and that is their
  only cooperation: what one thread stores, the others find and skip. The
  main searcher keeps the clock, prints `info`, and picks the move; when it
  finishes it sets the stop flag, and the scope waits for the helpers before
  `bestmove` is printed. Helpers add their nodes to a shared `AtomicU64`, so
  `info nodes` and `nps` count every thread. Weakened play (`Skill Level`,
  `UCI_LimitStrength`) always uses one thread: the levels are calibrated on
  one. Tests, `bench` and SPRT matches use the default, 1.
- **Stopping.** `stop: Arc<AtomicBool>` is shared by both threads. The main
  thread sets it on `stop`, `quit` or a new command. The search reads it
  every 2,048 nodes. `Relaxed` ordering is enough: the flag carries no other
  data, and `join()` synchronises afterwards.
- **Output.** `Output = Arc<Mutex<dyn Write + Send>>`. Both threads print
  through `send()`, which locks it, so lines never interleave. In tests the
  writer is an in-memory buffer, which makes UCI sessions testable.
- **Stack.** The search thread is created with a 64 MB stack
  (`SEARCH_THREAD_STACK`), so deep recursion is safe even in debug builds,
  where `negamax` frames are about 1.6 KB.
- **End of input.** At end of input, `finish()` waits for a normal search to
  complete, or stops an infinite one. That's why piped scripts such as
  `echo "go depth 6" | sober-chess` still print `bestmove`.

## Playing strength (`strength.rs`)

`Skill Level` 1–20 (or `UCI_Elo`, mapped onto a fractional level) weakens the
engine in two ways, both applied in `search.rs`:

- **Node cap.** `Strength::node_limit` grows about 1.65× per level, from 40
  positions at level 1. It starts at depth 2, so every level finishes one
  full iteration and never falls back to an arbitrary first move.
- **Evaluation noise.** `Searcher::evaluate` adds `Strength::noise`, up to
  ±12 centipawns per level below 20 (±228 at level 1).

The noise is a function of the position's hash and a per-game seed, not a
fresh random number per call. So within a game a position always gets the same
noise, which keeps the transposition table consistent (a stored score still
means the same thing when it's read back). `random_seed` gets a new seed for
each game from the standard library's randomly keyed `RandomState`, which
avoids a dependency on a random-number crate.

At level 20 both are off, and `bench` is unaffected.

## Testing

| Check | Catches | Run |
| --- | --- | --- |
| Unit tests in each file | Regressions in one module: FEN round trips, perft counts for 5 standard positions, the hash after every move against a recompute, mates found, evaluation symmetry, time budgets, UCI sessions | `cargo test --release` |
| Random-mover match (ignored by default) | A search that loses to random play | `cargo test --release -- --ignored` |
| `bench 5` node count: **58,803** | Any change to search behaviour. Refactors and speed-ups must leave it unchanged | `cargo run --release -- bench 5` |
| CI | Formatting, Clippy (`-D warnings`), tests, bench | every push and pull request |
| Games against Stockfish or an older version | Playing strength | `scripts/elo.sh`, [TOOLS.md](TOOLS.md) |

## Known limits

These are known, not bugs; each one is a good project:

- **No pruning beyond α-β.** There's no null-move pruning, late move
  reductions, futility pruning or aspiration windows. These are the biggest
  strength gains available.
- **Helpers don't vary their work.** All threads search the same depths in
  the same order; they differ only through timing and the shared table.
  Many engines make helpers skip some depths so they explore more widely.
- **`Move` is 24 bytes.** The table packs it into 16 bits, but everywhere
  else it's still three fields.
- **The TT always replaces.** A depth-preferred or bucketed scheme keeps
  valuable entries longer.
- **The net is small** (128 hidden values) and trained on 300,000 games.
  Bigger nets need far more games; see TODO.md section 6.
