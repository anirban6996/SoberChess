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
