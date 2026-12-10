# Learning programming with SoberChess

This guide is about the code, not about chess. It assumes you know C and some
C++ (pointers, the stack, malloc and free, threads and locks) and are new to
Rust and to reading a whole codebase.

For reference material, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
which covers how each part works and why, and [docs/TOOLS.md](docs/TOOLS.md),
which covers every command you'll run. [docs/ORIGINS.md](docs/ORIGINS.md)
explains the `origin:` tags that say where each tunable number came from.

It has four parts:

1. [The whole program on one page](#1-the-whole-program-on-one-page): the architecture.
2. [Two ways to watch it run](#2-two-ways-to-watch-it-run): a debugger, tests.
3. [Rust for a C programmer](#3-rust-for-a-c-programmer): every idea shown in a real line of this repo.
4. [Exercises](#4-exercises): small changes that teach something you can measure.

## 1. The whole program on one page

About 2,800 lines in 12 files. Two threads (more with the `Threads` option), one stream of text in and one out.

```
              stdin (text)                                   stdout (text)
                   │                                              ▲
 ┌─────────────────▼───────────────────────── main thread ───────┼───────┐
 │ main.rs     main(): picks "uci" or "bench"                    │       │
 │ uci.rs      run(): reads lines in a loop                      │       │
 │             Engine::handle(line): one big match on the command │       │
 │               "position" → Position::parse → Board (board.rs)  │       │
 │               "go"       → start_search: spawns a thread ──┐   │       │
 │               "stop"     → sets stop flag, joins thread    │   │       │
 └──────────────────────────────────────────────────────────┼───┼───────┘
                                                            │   │ send() locks the
 ┌──────────────────────────────────────── search thread ───▼───┴───────┐ shared Output
 │ search.rs   Searcher::search: depth 1, 2, 3 …                         │
 │               negamax → negamax … (recursion, one frame per ply)      │
 │                 movegen.rs  generate moves, try_move = clone + make   │
 │                 board.rs    make_move: change the array, XOR the hash │
 │                 tt.rs       hash table: Vec<Option<Entry>>            │
 │                 eval.rs     evaluate(board) → i32                     │
 │               quiescence → … (more recursion)                         │
 │ time.rs     how long to think · checks the stop flag every 2048 nodes │
 └───────────────────────────────────────────────────────────────────────┘
 data:  piece.rs (Piece, Color)  moves.rs (Move)  zobrist.rs (random keys)
```

How to read a codebase like this:

- **Start at the edges.** Find where input enters (`uci.rs` `run`, line
  351) and where output leaves (`send`, line 32). Everything else sits in
  between.
- **Find the data types first.** `Board` (`board.rs:84`), `Move`
  (`moves.rs:25`) and `Searcher` (`search.rs:86`). Functions are just things
  done to them.
- **Follow one request all the way through.** Pick a single line of input
  and trace it to the output. In gdb, a breakpoint on `send` followed by
  `bt` shows the whole path a line took to get there.
- **Don't read top to bottom.** Read a function, then jump to what it calls
  only when you need to know what that does.

## 2. Two ways to watch it run

### A debugger: pause the real thing

gdb stops the real program at any line, shows the call stack and the
variables, and steps from there. `rust-gdb` is gdb with Rust pretty-printers;
it comes with the Rust toolchain. Use the debug build: in release builds,
variables are optimised away and lines run out of order. First write the
engine's input to a file (`target/` is ignored by git):

```sh
cargo build
printf 'position startpos moves e2e4\ngo depth 4\n' > target/search.in
rust-gdb target/debug/sober-chess
```

Then, at the `(gdb)` prompt:

```
(gdb) break sober_chess::search::Searcher::negamax_node
(gdb) run < target/search.in
(gdb) bt                 # the call stack: count the negamax frames
(gdb) info locals
(gdb) p *board           # print the struct a reference points to
(gdb) info threads       # main thread waiting, search thread working
(gdb) info frame         # "frame at": where this frame starts
(gdb) p $sp              # the stack pointer: where it ends
(gdb) finish             # run until this call returns, show the value
(gdb) condition 1 ply == 6   # make breakpoint 1 stop only at ply 6
```

A useful first breakpoint is `start_search` in `src/uci.rs`, where the search
thread is created. Run `info threads` before and after you step over it.

**Frame sizes.** The stack grows down: `info frame` prints "frame at", the
top of this function's frame, and `p $sp` prints the stack pointer, its
bottom. Subtract them for the frame's size in bytes.

### Tests: ask a precise question

Every file ends with `#[cfg(test)] mod tests`. A test is the smallest program
that exercises one piece. Run one test with `cargo test fen_round_trips`.
Writing a test is the best way to check that you understand a function.

## 3. Rust for a C programmer

Sizes below were measured on this code with `std::mem::size_of`, on x86-64.

| Idea | In C you'd write | Here | Where |
| --- | --- | --- | --- |
| struct | `struct board {…}` | `pub struct Board {…}`: 280 bytes, by value | `board.rs:84` |
| enum = tagged union | `struct { int tag; union {…}; }` | `enum MoveFlag { Quiet, Capture, …, Promotion(PieceType) }`: 1 byte | `moves.rs:7` |
| nullable value | sentinel such as `-1` or `NULL` | `Option<Piece>`: 2 bytes, **the same as `Piece`**. Rust stores `None` in an unused bit pattern | `board.rs:85` |
| nullable pointer | `T *p = NULL` | `Option<&T>`: 8 bytes, compiled to a plain pointer | |
| error return | `return -1;` and `errno` | `Result<Board, String>`; `?` returns early on `Err` | `uci.rs:64` |
| pointer you may only read | `const T *` | `&T`: many at once allowed | `try_move(board: &Board, …)` |
| pointer you may write | `T *` | `&mut T`: only one at a time, checked at compile time | `make_move(&mut self, …)` |
| copy a struct | `*b = *a` / `memcpy` | `.clone()` (explicit) or `Copy` types (implicit) | `movegen.rs:220` |
| malloc / free | `malloc(sizeof *p)` … `free(p)` | `Box::new(…)`: freed automatically when the owner goes out of scope | `search.rs:116` |
| growable array | `{ptr, len, cap}` + `realloc` | `Vec<T>`: exactly those 24 bytes, with the data on the heap | `tt.rs:26` |
| string | `char *` | `String` (24 bytes, owned) / `&str` (16 bytes: pointer + length) | |
| global table | `static const uint64_t keys[…]` | `pub const KEYS`: **a copy at every use** (see exercise A). `static` = one copy | `zobrist.rs:22` |
| function pointer + context | `void (*cb)(void *ctx, …)` | `impl FnMut(&Report)`: a closure, compiled into a separate copy for each caller | `search.rs:160` |
| interface / vtable | struct of function pointers | trait: `impl fmt::Display for Move` gives `println!("{m}")` | `moves.rs:38` |
| `#ifdef` | `#ifdef DEBUG` | `#[cfg(test)]`, `#[cfg(sober_lab)]` | `search.rs:61` |
| macro | `#define` | `macro_rules!`: works on syntax, not text | `search.rs:61` |
| thread | `pthread_create` + `pthread_join` | `thread::Builder::new().stack_size(64 MB).spawn(…)` then `.join()` | `uci.rs:269`, `:292` |
| atomic flag | `atomic_bool stop` | `Arc<AtomicBool>`: `Arc` is a reference count, so both threads own it | `uci.rs:89`, `search.rs:450` |
| mutex | `pthread_mutex_t` + the data beside it | `Arc<Mutex<dyn Write + Send>>`: the lock *contains* the data, so you can't touch it unlocked | `uci.rs:29` |

**Ownership.** Every value has exactly one owner. When the owner goes out of
scope, the value is freed. That's `free()` inserted for you, at a place the
compiler can prove is correct.

Passing a value without `&` *moves* it, and the old variable can't be used
again. Look at `start_search` (`uci.rs:201`): the searcher is `take()`n out
of the engine, moved into the thread, and handed back by `join()`. Only one
thread can own it at a time, which is how Rust prevents a data race at
compile time rather than with a lock.

**Why the 64 MB thread stack?** The search recurses up to 128 plies, and each
`negamax_node` frame is about 1.6 KB in a debug build. You can see the real
frame sizes with gdb's `info frame` (section 2).

## 4. Exercises

Each one changes something small and lets you **measure** the effect. Work on
a branch (`git switch -c exercise-a`), and run `cargo test --release` after
each change.

**A. `const` versus `static`.** In a debug build, `put_piece` and
`remove_piece` (called by `make_move`) each have a stack frame of about
6,460 bytes, for three lines of code. Check it: in gdb, `break
sober_chess::board::Board::put_piece`, `run < target/search.in`, then
`info frame` and `p $sp`: "frame at" minus `$sp` is the frame size. That's the whole `KEYS` table (6,344 bytes), copied onto
the stack because `KEYS` is a `const`.
1. In `zobrist.rs`, change `pub const KEYS` to `pub static KEYS`.
2. Rebuild and measure the frame again. Each frame drops from about 6,460
   bytes to 112.
3. Compare `cargo build && target/debug/sober-chess bench 3` before and after.
   The debug build gets about 10% faster. Release builds barely change,
   because the optimiser had already removed the copies.

**B. Shrink `Move` from 24 bytes to 4.** `from` and `to` are `usize` (8 bytes
each) but only hold 0–63.
1. Make them `u8`, and fix every compiler error. The errors are the lesson:
   each one is a place that depended on the type.
2. `Entry` gets smaller too. Measure `bench`. The node count must stay at
   1,281,958, and nodes per second should go up.

**C. Watch the race condition.** Add `quit` as a third line of
`target/search.in`. Run it in gdb with a breakpoint on `negamax_node`, and
when it stops, `delete` the breakpoint and `continue`: the search ends almost
at once. While gdb held the search thread, the main thread read `quit` and
set the stop flag. Explain why it doesn't happen without a debugger (hint:
timing).

**D. Find the recursion limit.** Set a breakpoint in `negamax_node` with the
condition `ply == 6` (`condition 1 ply == 6` in gdb), run
`go depth 8`, and count the frames in the call stack. Compare their total
with the 64 MB stack.

**E. Break a test, then write one.** `make_move` updates the hash with XOR,
and the test `incremental_hash_matches_recompute` (`movegen.rs`) checks it
against `compute_hash` over thousands of positions.
1. Comment out one `self.hash ^= …` line in `make_move`.
2. Run `cargo test hash`, read the failure, and put the line back.
3. Write a test of your own in `board.rs`: after `e2e4` from the start,
   `en_passant` is `Some(44)` (e3), and after a reply such as `g8f6` it's
   `None`. Use `crate::movegen::legal_moves` to find the move by its
   `to_string()`.

## Also in this repo

- `lab/`: a chess-side visualiser (the evaluation term by term, the search
  tree node by node), built from the same `src/` compiled to WebAssembly.
  Run it with `lab/build.sh serve`.
- `scripts/elo.sh`: measures playing strength against Stockfish.
