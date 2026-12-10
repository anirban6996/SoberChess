# NNUE

SoberChess's neural-network evaluation, built from scratch: the weights start
random and are trained only on SoberChess's own self-play games
([docs/DATA.md](DATA.md)). No pretrained network and no outside data.

## The network

```text
  768 inputs per point of view      (ours/theirs) × 6 kinds × 64 squares
    → H hidden values, twice        once seen from the side to move, once from the other
    → clipped ReLU                  clamp to [0, 1]
    → 1 output                      centipawns, for the side to move
```

Each side sees the board as if it were White (Black's view mirrors the
ranks), so one set of weights serves both colours. A colour-mirrored position
scores exactly the same; a test checks it.

**Why it's fast ("efficiently updatable").** The hidden values are a bias plus
one weight column per piece on the board. A move changes two to four squares,
so the search keeps the sums (the *accumulators*, one pair per ply) and adds
or subtracts only those columns. A test checks that this always equals a
full recompute.

**Integers.** The engine runs `i16` weights. The trainer works in floats, then
converts:
- `qa`, the hidden-layer scale: a hidden value is at most its bias plus its 32
  largest weights (a position has at most 32 pieces), so `qa` is the largest
  scale that keeps that within `i16`. No accumulator can overflow.
- `qb`, the output scale: the output weights in centipawns, scaled as far as
  `i16` allows.

Both are stored in the file. On a first small net they changed the
evaluation by 0.5 cp on average.

## Training

```sh
sober-chess datagen 25000 data/games.txt threads=16      # or download a data-* release
sober-chess nnue-train data/games.txt out=data/nnue.bin hidden=128 epochs=10 threads=16
```

Settings: `hidden`, `epochs`, `batch`, `lr`, `result-weight`, `threads`,
`seed`. It writes the network and `<out>.txt`, which records how it was made
and the error after every epoch.

The target for each position is
`result-weight · result + (1 − result-weight) · sigmoid(score / scale)`: how
the game ended, mixed with what the search thought. `scale` is fitted to the
search scores, as in Texel tuning. The last tenth of the file (whole games)
is held back to measure overfitting.

## Using a network

```text
setoption name EvalFile value data/nnue.bin    # NNUE
setoption name EvalFile value <empty>          # back to the hand-written evaluation
eval                                           # prints both
```

## Where the numbers come from

Every constant has an `origin:` tag ([ORIGINS.md](ORIGINS.md)). The Adam
settings are the paper's defaults (`copied`); the hidden size, batch size,
result weight and starting biases are `guess`es to be tuned by SPRT; the
first layer's starting range and both quantisation scales are `derived`.
