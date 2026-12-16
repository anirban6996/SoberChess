# Net v2.1: output buckets

Net v2.1 is net v2.0 with **eight output layers instead of one**. The engine
picks the layer by the number of pieces on the board, so the same hidden
values can be weighed differently in the opening and in the endgame. It's
trained from random weights on the same SoberChess self-play data as v2.0.

**Result: +25.6 ± 10.2 Elo over net v2.0** at 40+0.4 with the current search.

## How it works

| Bucket | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pieces on the board | 2–4 | 5–8 | 9–12 | 13–16 | 17–20 | 21–24 | 25–28 | 29–32 |
| Training positions (million) | 1.2 | 5.4 | 4.2 | 3.2 | 2.8 | 2.7 | 3.0 | 3.9 |

The hidden layer (768 → 2×128) is shared, so updating it after a move costs
the same as before; an evaluation adds one count of the pieces.

Net files with buckets are format version 2 (a bucket count, then one output
layer per bucket). Version 1 files still load, as a net with one bucket, and
play as before.

## Training

`trainer/train.py` on a free Colab T4 GPU, about 16 minutes (31 s a round):

```
python3 trainer/train.py v2.0-data.bin --out sober.nnue --hidden 128 --buckets 8 --epochs 30 --result-weight 0.25 --seed 1
```

| | v2.0 | v2.1 |
|---|---:|---:|
| Output layers | 1 | 8 |
| Best validation error (round) | 0.009729 (29) | **0.009592** (25) |
| File size | 197,404 bytes | 201,048 bytes |
| SHA-256 | `0ccf1dfc…` | `8eb3eecda4ece5d727e9fc22763a817c1a25aef7c2629ee8a91dc1552cc1e441` |

Data: the 26.4 million positions of [`data-nnue-v2.0`](DATA.md). On 200
held-back positions the engine's evaluation equals the trainer's on all 200.

## Matches against net v2.0

SPRT, gain bounds [0, 5] normalized Elo, α = β = 0.05, 1 thread, 16 MB hash.

| Search on both sides | Time control | Machine | Games | W / L / D | Pentanomial | LLR | Elo |
|---|---|---|---:|---|---|---:|---:|
| current (search v2) | 8+0.08 | VM | 3,586 | 1040 / 877 / 1669 | 88, 405, 686, 484, 130 | 2.98 | **+15.8 ± 8.0** |
| current (search v2) | 40+0.4 | VM | 2,012 | 547 / 399 / 1066 | 35, 202, 424, 270, 75 | 2.97 | **+25.6 ± 10.2** |
| before search v2 | 8+0.08 | laptop | 2,168 | 738 / 566 / 864 | 72, 227, 370, 287, 128 | 2.96 | +27.6 ± 11.3 |
| before search v2 | 8+0.08 | VM | 3,662 | 1160 / 987 / 1515 | 119, 411, 642, 496, 163 | 2.96 | +16.4 ± 8.4 |
| before search v2 | 40+0.4 | VM | 2,118 | 641 / 481 / 996 | 52, 225, 388, 299, 95 | 2.96 | +26.3 ± 10.7 |

All five passed; no game ended by time loss, illegal move or crash. The laptop
match and the older 40+0.4 match were each paused once and resumed. A match
stopped as soon as it passes tends to overstate the gain, and these are gains
against our own previous net, not a rating against other engines.

The net and every game: CC0 release
[`sprt-pr52-net-v2.1`](https://github.com/anirban6996/SoberChess/releases/tag/sprt-pr52-net-v2.1).

## Using it

```
setoption name EvalFile value net-v2.1.nnue
```

Releases up to 0.2.0 ship net v2.0 and can't read this file.
