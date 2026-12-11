# Contributing to SoberChess

Thanks for helping. This file covers the rules, the checks a pull request
must pass, and how strength changes are tested. For how the code works, start
with [LEARNING.md](LEARNING.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md);
every command is in [docs/TOOLS.md](docs/TOOLS.md).

## Ground rules

1. **No dependencies.** The engine uses only Rust's standard library. That
   keeps it small, portable, and readable end to end.
2. **Every number has a known origin.** Each tunable constant carries an
   `origin:` tag: `copied`, `guess`, `derived`, `measured` or `algorithm`
   ([docs/ORIGINS.md](docs/ORIGINS.md)). Tag the ones you add. If a value
   comes from another engine or a paper, say so: `origin: copied — <source>`.
   That's allowed; hiding it isn't.
3. **Built from scratch.** No pretrained networks and no evaluation weights
   taken from other engines. The evaluation is tuned only on SoberChess's own
   games ([docs/DATA.md](docs/DATA.md)).
4. **Strength claims are measured.** A change meant to make the engine
   stronger needs an SPRT result (below). A change that shouldn't affect
   play must keep the `bench` node count, or explain why it moved.

## Workflow

1. Fork the repo and create a branch: `git switch -c my-change`.
2. Make the change, with a test where one makes sense. Each file ends with
   its own `#[cfg(test)] mod tests`.
3. Run what CI runs:

   ```sh
   cargo fmt --check
   cargo clippy --all-targets --locked -- -D warnings
   cargo test --release --locked -- --include-ignored
   cargo run --release -- bench     # note the node count
   (cd lab && cargo clippy --release --locked -- -D warnings)
   ```

   The lab (`lab/`) compiles the same `src/` files to WebAssembly, so an
   engine change can break it. It needs `rustup target add wasm32-unknown-unknown`.
4. Open a pull request against `master`. The template asks what changed, why,
   how you tested it, the strength result, and the origins of new constants.
5. CI runs on Linux, Windows and macOS. On your first pull request, a
   maintainer has to approve the run before it starts. `master` only accepts
   pull requests whose Linux checks (`check`, `lab`) pass and that are up to
   date with `master`.

## Testing strength

`scripts/sprt.sh` plays your working tree against another version with
[fastchess](https://github.com/Disservin/fastchess) until the result is
statistically clear:

```sh
scripts/sprt.sh            # gain test against master: bounds [0, 5]
scripts/sprt.sh --nonreg   # "doesn't lose" test: bounds [-5, 0]
```

A clear result can take thousands of games, which is hours on a laptop. If
you can't run it, open the pull request anyway and say so: a maintainer will
run it. Paste the final `Elo` and `LLR` lines into the pull request.

### Time control

Results depend on the time control, so every number is reported with it, and
with the hardware it ran on (a faster CPU is like a longer time control).

- **Short (STC): 8+0.08.** Every strength change starts here: fast, so a
  result comes in a few hours.
- **Long (LTC): 40+0.4, confirmation.** Needed before merging a change that
  gained **10+ Elo at STC**, and for **any time-management change**. Some
  ideas, especially pruning and time use, behave differently with more time.
  - Most changes: a "doesn't lose" test, `ELO0=-5 ELO1=0 TC=40+0.4`.
  - Time management: a gain test, `ELO0=0 ELO1=5 TC=40+0.4`, because its
    whole effect depends on the clock.

  An LTC test takes about five times longer per game; run it on the test
  machine, overnight.
- **Rating against Stockfish: 120+1** (`scripts/elo.sh`, the default).
  Stockfish calibrates `UCI_Elo` at 120s+1s, anchored to CCRL 40/4, so only a
  rating at that time control is on its scale. Shorter runs are quick looks:
  label them with their TC and don't put them next to real ratings.

### When a strength change is merged

Every merged change that gains Elo gets:

1. **A pull request description that explains it:** why it gains (usually
   "the same search in fewer nodes, so deeper"), the method (time control,
   openings, adjudication, SPRT bounds, what it was tested against) and where
   it ran (machine, cores, games at a time), for both the STC and, when
   required, the LTC test. The template has the sections.
2. **A data release** named `sprt-pr<N>-<topic>`, at the merge commit, never
   marked Latest, CC0. It holds every game (`games.pgn`), the fastchess log,
   fastchess's `config.json`, `run.env` (engines, settings, `bench` counts), a
   README with the results and method, and `SHA256SUMS`. The pull request
   links to it. Example: [`sprt-pr19-null-move-lmr`](https://github.com/anirban6996/SoberChess/releases/tag/sprt-pr19-null-move-lmr).
3. **The label** `sprt: passed`.

## Good places to start

- [TODO.md](TODO.md): the working plan, in order.
- Issues labelled `good first issue`.
- A bug? Use the bug report form: the exact UCI commands that trigger it help
  most.

## License

By contributing, you agree that your code is released under the project's
[GPL-3.0-or-later](LICENSE) license. Training data is released separately
under CC0 ([docs/DATA.md](docs/DATA.md)).
