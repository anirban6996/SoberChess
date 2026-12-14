# How playing strength is measured

SoberChess reports its strength on two scales. [ELO.md](ELO.md) has the
numbers; this page says how they are measured and how far to trust them.

| | CCRL Blitz (main) | Stockfish UCI_Elo (second opinion) |
|---|---|---|
| Opponents | engines with ratings on the [CCRL Blitz list](https://computerchess.org.uk/ccrl/404/), each at full strength | Stockfish, weakened with `UCI_LimitStrength` and `UCI_Elo` |
| Where the opponents' ratings come from | each one's hundreds to thousands of games on that list | one formula Stockfish fitted in 2023 |
| How the opponents play | their normal style | near full strength, with deliberate random mistakes |
| Trust | good, within the limits below | rough: expect ±100 or more |

Neither is an official rating. Only CCRL testing SoberChess on their own
machines would give it a place on their list.

An SPRT test (see [TOOLS.md](TOOLS.md#measuring-strength)) answers a different
question: did a change make SoberChess stronger than the version before it? It
is far more sensitive for that, but it says nothing about strength against
other engines.

## CCRL Blitz gauntlet

### Time control

CCRL Blitz plays 2 minutes plus 1 second per move, scaled to their reference
computer (the list says "Equivalent to 2'+1" on an Intel i7-4770K"). The
gauntlet plays **120+1 on our own hardware**, without that scaling. Every engine
in the match gets the same speed, so differences between them stay close; see
"Accuracy" for what remains.

### The engine under test

The **release download**, not a local build: for 0.2.0-dev.1, the
`linux-x86_64` archive from the GitHub release, with the net it ships
(`sober.nnue`, net v2.0). Its checksum was verified against the release's
`SHA256SUMS.txt`.

### Opponents

Opponents are chosen so that their ratings sit on both sides of SoberChess's
expected rating, so that every pairing ends between roughly 25% and 75%, where
a score says the most. Each opponent is the official version: either the
author's own release download, or the author's source at a release tag,
compiled with the author's own build file and no changes. Opponents are only
opponents: no code, data or evaluation from them goes into SoberChess.

| Opponent | CCRL Blitz (list of 2026-12-12) | Where it came from | SHA-256 of the binary |
|---|---|---|---|
| Stash 21.0 | 2713 ± 14 (1,493 games) | source at tag `v21.0` of [mhouppin/stash-bot](https://github.com/mhouppin/stash-bot), `make ARCH=x86-64-bmi2` | `e35a14d0649daefa…` |
| Tofiks 1.6.0 | 2774 ± 16 | release `v1.6.0` of [likeawizard/tofiks](https://github.com/likeawizard/tofiks), `linux-avx512` binary | `80e07de3f2151643…` |
| byte-knight 4.0.0 | 2862 ± 15 | release `v4.0.0` of [DeveloperPaul123/byte-knight](https://github.com/DeveloperPaul123/byte-knight), Linux binary | `47770d8bc71755fc…` |
| Daydreamer 2.0.0-pre2 | 2899 ± 9 | release `2.0.0-pre2` of [AaronBecker/daydreamer](https://github.com/AaronBecker/daydreamer), Linux binary | `c92e61f1901998c8…` |
| Stash 25.0 | 2932 ± 18 (874 games) | source at tag `v25.0`, `make ARCH=x86-64-bmi2` | `9033aa194a305082…` |
| Stockfish 19 at `UCI_Elo` 2750 | not on the list: on the UCI_Elo scale, and left out of the CCRL fit | release `sf_19` of [official-stockfish/Stockfish](https://github.com/official-stockfish/Stockfish), `linux-x86-64-universal` | `0f83d24cc46d2c66…` |

Checks before the games:

- Stash 25.0's `bench` gives 15,822,594 nodes, the number its author recorded
  in the `v25.0` commit, so our build searches exactly like the author's. Stash
  21.0's tag records no bench number, so that build isn't checked this way.
- Every engine answered `uci` and played a legal move from the start position.
- Tofiks doesn't answer a fixed `go movetime`, but plays normally with a clock,
  which is all the gauntlet uses.

Engines tried and not used: Komodo (komodochess.com now redirects to
chess.com, and no free Linux version could be found); chess.com's own engine
(not available to download); Crafty and GNU Chess (they speak the XBoard
protocol only, and the match tool, fastchess, speaks UCI).

### Conditions, the same for every engine

- 1 search thread each. Stash 21.0, Tofiks and Daydreamer have no `Threads`
  option and are single-threaded anyway.
- 64 MB hash each; no pondering; no endgame tablebases.
- Openings from `8moves_v3.pgn`, in random order. Each opening is played twice,
  once with each colour, so neither side gets the better openings.
- The same adjudication for all games: a draw after move 40 when both
  engines' scores stay within 10 centipawns for 8 moves; a loss when both
  engines agree for 3 moves that one side is down 800 centipawns or more; a
  draw at 250 moves.
- A time margin of 100 ms for every engine: a move that overruns the clock by
  less than that doesn't lose. The first 286 games of the 0.2.0-dev.1 run had
  no margin, and Tofiks lost 4 games by exactly 1 ms, which says more about
  the match tool's zero tolerance than about either engine; ELO.md shows the
  rating with those games counted as draws too.
- fastchess 1.8.3, 8 games at a time on an Oracle Cloud VM.Standard.E5.Flex
  with 8 cores (16 threads, AMD EPYC 9J14), so each engine has a core to
  itself while it thinks.

### From games to a rating

1. For each opponent, count SoberChess's wins, draws and losses. A draw counts
   as half a win.
2. Fit one rating to all games together: the rating R that makes the results
   most likely when the expected score against an opponent rated O is
   1 / (1 + 10^((O − R) / 400)), with each opponent fixed at its CCRL Blitz
   rating. Stockfish's games are left out of this fit (their `UCI_Elo` isn't a
   CCRL rating) and fitted separately on the UCI_Elo scale.
3. The ± is the 95% interval of that fit (from the Fisher information). With
   1,200 games it is about ±20 to ±25.
4. Each opponent's row also shows the rating implied by that pairing alone.
   They should roughly agree; if one is far off, that opponent plays SoberChess
   unusually well or badly (style), which is why several opponents are used.

`scripts/elo_report.py gauntlet <run-dir>` does all of this from the PGN files
and a `run.json` that lists the opponents' ratings, and writes the summary that
`scripts/elo.sh --history` turns into [ELO.md](ELO.md).

### The 0.2.0-dev.1 run, in three parts

The run grew while it was played; every finished game counts in the fit.

| Part | Games | Opponents | Time margin |
|---|---:|---|---|
| 1 | 156 | Stash 21.0, Stash 25.0, Stockfish at 2750 | none |
| 2 | 130 | all six | none |
| 3 | 900 | all six | 100 ms |

Part 2 added three opponents for a broader pool. Part 3 added the time margin
after Tofiks's 1 ms losses. fastchess can't resume a gauntlet of more than two
engines, so each change started a new part instead of continuing the old one.
In all 1,186 games, SoberChess lost no game on time, made no illegal move and
never crashed.

Every game, the exact commands, logs and settings of the 0.2.0-dev.1 run are
in the CC0 release
[`data-rating-v0.2.0`](https://github.com/anirban6996/SoberChess/releases/tag/data-rating-v0.2.0).

### Accuracy: what the ± doesn't include

- **The opponents' own ratings are uncertain** (±9 to ±18 each). With five
  opponents the errors partly cancel; together they add roughly ±7 to ±10.
- **Ratings depend on the opponent pool.** A rating against these five engines
  can differ from one against CCRL's whole pool, typically by a few tens of
  Elo. More opponents, spread around SoberChess's rating, make this smaller.
- **Faster hardware than CCRL's reference.** The EPYC VM is faster than an
  i7-4770K, so all engines search deeper than on CCRL. Engines gain different
  amounts from extra time, so this can move the result a little, probably by
  less than ±20, in an unknown direction.
- **Different openings and adjudication than CCRL's.** Small, but not zero.
- **Opponents' time losses.** Stash 21.0 sometimes overruns its clock in very
  long endgames (4 to 5 seconds over, in drawn positions; the VM was half
  busy, so not overload), a real loss that CCRL would count too. Tofiks lost 4
  games by 1 ms before the margin was added. Daydreamer once quit in the
  middle of a game. The fit counts all of these as played (our wins); ELO.md
  also shows the rating with every such forfeit counted as a draw, and the
  difference is the most they can matter.

So a CCRL Blitz estimate of, for example, 2830 ± 25 is best read as "probably
between about 2790 and 2870 on CCRL Blitz".

## Stockfish UCI_Elo

Stockfish can play weaker on purpose: with `UCI_LimitStrength` on, it plays at
the strength set by `UCI_Elo` (1320 to 3190 in Stockfish 19). It does this by
searching normally and then sometimes choosing a worse move at random.

How the numbers were set: in January 2023 Stockfish's developers played
Stockfish at each skill level against many Stash versions rated by CCRL, and
fitted a formula from Elo to skill level (Stockfish commit
[a08b8d4](https://github.com/vondele/Stockfish/commit/a08b8d4e9711c2),
pull request 4341; Stockfish 19's `src/search.h` still names it). In the
commit's own words, the Stash ratings in that fit are "only to within ±100
Elo of CCRL, probably because it depends quite a bit on the opponent pool".
The commit doesn't say at what time control the fit was made.

Why it is the rougher scale:

- The fit is ±100 Elo by its own author's account.
- It was made with the Stockfish of 2023. Stockfish 19 at the same skill level
  is a different player.
- A weakened Stockfish doesn't play like an engine of that rating: it plays
  very strong moves, then random weaker ones. An engine that punishes random
  errors well scores more against it than its CCRL rating says. The
  0.2.0-dev.1 gauntlet shows both results side by side in [ELO.md](ELO.md).

`scripts/elo.sh` measures on this scale alone (games against Stockfish at a
few `UCI_Elo` levels), and gauntlet runs report it next to the CCRL estimate.
Runs at a shorter time control than 120+1, such as the first measurement of
0.1.0 (10+0.1), are quick looks and can't be compared with 120+1 results.
