## What

<!-- What changed, in a few lines. -->

## Why

<!-- The problem it solves, or the TODO.md item. -->

## Tested

<!-- cargo test, perft/bench, scripts/timing.py, the lab... and what came out. -->

## Strength

<!-- Only for changes that affect play (label `strength`). Delete otherwise.
     See CONTRIBUTING.md, "When a strength change is merged". -->

**Why it gains:** <!-- the mechanism: e.g. same depth in fewer nodes, a
better evaluation, less time wasted -->

- bench: <old> → <new> nodes

**Where:** <!-- machine, CPU, cores, games at a time -->

**Method:** <!-- tc, hash, threads, openings, adjudication, SPRT bounds and
model, tested against which commit. A gain of 10+ Elo at STC, or any
time-management change, also needs the LTC (40+0.4) test: CONTRIBUTING.md,
"Time control". -->

| Test | TC | New vs base | Games | Elo | Pentanomial | LLR | Verdict |
|---|---|---|---|---|---|---|---|
| STC | 8+0.08 |  |  |  |  |  |  |
| LTC | 40+0.4 |  |  |  |  |  |  |

**Health:** <!-- crashes, illegal moves, time losses -->

**Data:** <!-- the sprt-pr<N>-<topic> release with games, logs and settings -->

Label `sprt: passed` or `sprt: failed`.

## Origins

<!-- New or changed constants: their `origin:` tags (docs/ORIGINS.md). -->
