# Training data

Positions from SoberChess's own self-play games, labelled with the search
score and the game's result. Used for Texel tuning (`sober-chess tune`) and,
later, NNUE training. Published as GitHub Releases named `data-*`.

**License: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)**
(public domain). Use it for anything, no attribution needed (though a link
back is welcome). The engine's code stays GPL-3.0.

## Format

Plain text, one position per line:

```text
<FEN> | <score> | <result>
r1bq1knr/pppp1p1p/8/4p3/8/3P2PB/PPP1PP1P/RN1QK2R w KQ - 0 8 | 115 | 1.0
```

- `score`: the search score in centipawns, **from White's point of view**.
- `result`: the game's outcome **from White's point of view**: `1.0` White
  won, `0.5` draw, `0.0` Black won.
- Each game's positions are on consecutive lines, in move order. To hold
  back data for validation, split by game (for example the end of the file),
  not by line: positions from one game share its result.

## How it's made

`sober-chess datagen` (src/datagen.rs):

- Each game starts with 8 random legal moves, so openings vary.
- The engine then plays both sides at a fixed node count per move.
- Kept: quiet positions only. Skipped: positions in check, positions whose
  best move is a capture or promotion, and positions with a mate score.
- A game ends by mate, stalemate, threefold repetition, the 50-move rule,
  insufficient material, or after 400 plies (scored as a draw).

Positions come only from SoberChess's games: no positions, scores or results
from other engines or databases.

**Know its limits:** the scores come from the version of the engine that
played the games. For the first data set that was an evaluation built partly
from copied, hand-written tables (see docs/ORIGINS.md). The *results* are
the outcomes of those games, so they reflect that engine's strength
(about 2160 Elo), not perfect play.

## Data sets

### `data-texel-25k`

| | |
|---|---|
| Positions | 1,832,170 |
| Games | 25,000 |
| Command | `sober-chess datagen 25000 texel-25k.txt threads=16 seed=20261210` |
| Generator | commit `be946d2` (5,000 nodes a move) |
| Generated | 2026-12-10, on the cloud VM (docs/VM-LOG.md) |
| File | `texel-25k.txt.gz` (22 MB; 118 MB unpacked) |
| SHA-256 (unpacked) | `1d8f360f9c340387257795579f660261ed153276045c42b5cb4eb633d9b8de13` |
| SHA-256 (gzip) | `92062b2bec2be48b21d8a118b993a2d7e79feaca235f70e2bffcd925f878bd8c` |
| Positions by result | White won 48.0%, draw 15.6%, Black won 36.5% |
| Positions per game | about 73 |

Not exactly reproducible: with several threads, which thread plays which
game depends on timing. Same command, same kind of data, different file.

Used for the first Texel tuning: validation error 0.1204 vs 0.1225 for the
previous weights.

```sh
gh release download data-texel-25k -R anirban6996/SoberChess
sha256sum -c texel-25k.sha256
gunzip texel-25k.txt.gz
```

### `data-nnue-v1.1`

The data net v1.1 was trained on, with the network itself, the training
notes, and the raw files it came from. Full write-up, including what went
wrong: [docs/NNUE-V1.1.md](NNUE-V1.1.md).

| | |
|---|---|
| Positions | **13,506,158 unique** (23,695,675 lines before removing repeats) |
| Generators | four builds, all at 5,000 nodes a move, with two different evaluations (table below) |
| Generated | 2026-12-10 to 2026-12-11: laptop, the micro VM, and the cloud VM for `texel-25k` |
| Packed file | `v1.1-data.bin.gz` (119 MB; 918 MB unpacked), made by `trainer/prep_data.py` |
| SHA-256 (unpacked) | `3f3cd90dec01753e1d417b4157fdc4e564c0ab4f9245d00f6fd2b9abaaf09e62` |
| SHA-256 (gzip) | `c13ec79521ec9a643780a54a6eb9fe1a9e485cb7509519b6de3f9d8fa5f4089c` |
| Network | `sober.nnue` (SHA-256 `308d6f9a0ee48f6c495c7fdd961a510935837d1b3feb037bef11c4414f3bf5d6`), with `sober.nnue.txt` (how it was trained) and `sober.nnue.check` (200 positions with their exact evaluation) |

The packed file is 68-byte records (pieces, score, result, side to move; see
`trainer/prep_data.py`), with every position appearing once: a position seen
in an earlier file is skipped. The raw text files are included as
`<name>.txt.gz`, in the usual format above.

| File | Lines | New positions kept | Generator (search; evaluation that gave the scores) |
|---|---|---|---|
| `texel-25k` (release `data-texel-25k`) | 1,832,170 | 1,817,365 | `be946d2`: alpha-beta, no null move or LMR; hand-written evaluation, partly copied tables |
| `laptop-30k-seed2000003` (stopped early) | 50,257 | 49,889 | `a475790`: same search as `be946d2`; **Texel-tuned** evaluation (fitted from zero on `texel-25k`) |
| `laptop-30k-seed2000004` (stopped early) | 63,793 | 62,521 | `a475790` |
| `laptop-30k-seed2000005` | 2,128,403 | 2,009,130 | `a475790` |
| `micro-20k-seed1000003` | 1,424,191 | 1,362,828 | `a475790` |
| `laptop-new-30k-seed3000001` | 2,334,134 | 2,291,015 | `054f6bf`: + null move, LMR; master's hand-written evaluation, partly copied tables |
| `laptop-new-30k-seed3000002` | 2,336,793 | 1,141,442 | `054f6bf` |
| `laptop-new-30k-seed3000003` | 2,333,852 | 576,489 | `054f6bf` |
| `laptop-new-30k-seed3000004` | 2,325,922 | **1,557** | `054f6bf` |
| `laptop-new-30k-seed3000005` | 2,332,599 | 570,701 | `054f6bf` |
| `laptop-new-30k-seed3000006` | 2,329,295 | **1,546** | `054f6bf` |
| `laptop-new-30k-seed3000007` (stopped early) | 716,890 | 682,324 | `5b7d2cb`: + RFP, aspiration, futility, LMP, SEE |
| `laptop-new-30k-seed3000008` | 2,552,291 | 2,486,653 | `5b7d2cb` |
| `laptop-new-30k-seed3000009` (stopped early) | 935,085 | 452,698 | `5b7d2cb` |

Commands were `sober-chess datagen 30000 <file> threads=4 seed=<seed>` (laptop;
3 and 2 threads for seeds 2000003 and 2000004) and `datagen 20000 <file>
threads=2 seed=1000003` (micro VM). **The low "new" counts are a bug,** not
chance: see "Bugs, limitations and lessons" in [NNUE-V1.1.md](NNUE-V1.1.md).

```sh
gh release download data-nnue-v1.1 -R anirban6996/SoberChess
sha256sum -c data-nnue-v1.1.sha256
gunzip v1.1-data.bin.gz
```
