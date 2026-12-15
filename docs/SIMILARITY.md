# Similarity test

Does SoberChess play like an engine it might have been copied from? This test
compares the moves engines choose in the same positions. An engine copied from
another, or built on its evaluation, picks the same move far more often than
two unrelated engines do.

**Result for 0.2.0-dev.1: no sign of copying.** SoberChess chose the same move
as Stockfish in 46.4% of positions, inside the range of unrelated pairs (42.6%
to 49.4%). The one related pair, two versions of Stash, stands out at 65.6%.

This is supporting evidence, not proof: an engine can be original and still
play like another, and a copy can be changed until it doesn't. The project's
real safeguards are in the code's history and in [ORIGINS.md](ORIGINS.md):
every constant derived or measured, and the net trained from random weights on
SoberChess's own games only.

## Method

### Positions

From the [Lichess open database](https://database.lichess.org/) (CC0), the
games of January 2013: human games, so no engine's own play chose the
positions.

1. One position per game, at a random ply between 20 and 100 (fixed seed, 1).
2. Not in check, at least 10 legal moves, and no position twice.
3. Only positions with **more than one good move**: Stockfish 19 at full
   strength (2 best lines, depth 12) must score the best move within ±200
   centipawns, and the second-best within 50 centipawns of it. With one obvious
   move every engine agrees, and the test measures nothing.

4,000 of 17,309 candidate positions passed; the first 2,000 were used for the
final run. `scripts/similarity/positions.py` does this.

### Engines

| Engine | Why it is in the test |
|---|---|
| SoberChess 0.2.0-dev.1 (net v2.0), the release download | the engine being checked |
| Stockfish 19, full strength (official release binary) | the strongest open engine, the one a copy would most likely come from |
| Stash 21.0 and Stash 25.0 (built from their release tags) | one author, shared code: a known **related** pair, to show what related looks like |
| SoberChess with no net (its hand-written evaluation) | the same search with a different evaluation: shows how much the evaluation decides the move |

### Settings

Each engine gets each position on its own, starting fresh (`ucinewgame`), with
**500 ms** to think, 1 thread and 16 MB of hash; one engine ran at a time.
`scripts/similarity/moves.py` records the moves, and
`scripts/similarity/matrix.py` counts how often each pair agrees. Every
recorded move was checked to be legal in its position (all 10,000 were).

## Results

Same move chosen, 2,000 positions, 500 ms per move:

| | SoberChess | SoberChess, no net | Stash 21.0 | Stash 25.0 | Stockfish 19 |
|---|---:|---:|---:|---:|---:|
| **SoberChess** | | 46.4% | 47.5% | 49.4% | **46.4%** |
| **SoberChess, no net** | 46.4% | | 45.8% | 49.3% | 38.8% |
| **Stash 21.0** | 47.5% | 45.8% | | **65.6%** | 42.6% |
| **Stash 25.0** | 49.4% | 49.3% | 65.6% | | 44.9% |
| **Stockfish 19** | **46.4%** | 38.8% | 42.6% | 44.9% | |

Each number is uncertain by about ±2.2 points (95%), from the number of
positions.

How to read it:

- **The test can tell related engines apart.** The two Stash versions agree on
  65.6%, 16 points above any other pair.
- **SoberChess and Stockfish agree on 46.4%**, in the same range as pairs known
  to be unrelated (Stash 21.0–Stockfish 42.6%, Stash 25.0–Stockfish 44.9%), and
  less often than SoberChess agrees with either Stash.
- **The evaluation decides the move.** SoberChess with and without its net
  shares every line of search code, yet agrees on only 46.4%: the net
  evaluates very differently from the hand-written evaluation it replaced.

### The first run, which didn't work

A first run gave each engine **100 ms** on all 4,000 positions. There, the
related Stash pair agreed on 42.9%, no more than unrelated pairs (29.6% to
44.2%), so that run couldn't tell related engines apart, and it says nothing
either way. With so little time, and positions chosen to have two good moves,
many choices are close to a coin flip. Five times more time lets each engine's
own judgement show, and the second run separates the related pair clearly. Both
runs' tables and moves are in the data release.

## Limits

- **Fixed time, not fixed depth.** A faster engine searches deeper in 500 ms.
  Engines of similar strength suffer least from this, which is why the
  opponents are near SoberChess's strength except Stockfish.
- **Stockfish chose which positions count.** Its two best moves had to be
  close. That shouldn't favour agreement with Stockfish, since its own choice
  between two close moves was then made at a different time and depth, but it
  is a choice made by one of the engines being compared.
- **Not every engine.** It shows SoberChess isn't a copy of these engines;
  other engines weren't tested.

## Data

Positions, every engine's moves, both tables and the scripts' settings are in
the CC0 release
[`data-rating-v0.2.0`](https://github.com/anirban6996/SoberChess/releases/tag/data-rating-v0.2.0),
together with the rating games of [ELO.md](ELO.md).

## Reproduce

Needs Python 3 with [python-chess](https://python-chess.readthedocs.io/)
(`pip install chess`), `zstd`, and the engines.

```sh
scripts/similarity/positions.py lichess_db_standard_rated_2013-01.pgn.zst stockfish 4000 positions.epd
head -2000 positions.epd > positions-2000.epd
scripts/similarity/moves.py positions-2000.epd 500 moves/SoberChess.txt ./sober-chess
scripts/similarity/moves.py positions-2000.epd 500 moves/Stockfish-19.txt ./stockfish
# ... one line per engine, then:
scripts/similarity/matrix.py SoberChess=moves/SoberChess.txt Stockfish-19=moves/Stockfish-19.txt ...
```
