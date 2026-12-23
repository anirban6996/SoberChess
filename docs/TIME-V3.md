# Time management v3: a lower hard limit

## The problem

On Lichess (5+3), SoberChess spent 33 s on 2. Nf3: it started a new depth,
predicting it would finish before the soft limit, and the depth ran until the
hard limit (3 × the basic plan) cut it off.

It isn't rare. In the 5,599 games of the net v2.1 match (8+0.08 and 40+0.4),
measured with `scripts/time-v3/think_times.py`:

| Time / basic plan | 8+0.08 | 40+0.4 |
|---|---:|---:|
| median | 1.26 | 1.30 |
| over 1.6 (the soft limit) | 31.5% | 33.4% |
| over 2.0 | 15.7% | 15.8% |
| over 2.9 (at the hard limit) | 6.4% | 6.5% |

7.1% of all thinking time was spent beyond 2 × the plan, mostly on depths that
never finished.

## The measurement

`scripts/time-v3/iterations.py`: 2,000 positions from our own data (big-34,
every 15,000th line), each searched for 6 s with v2.1 (master 4a4f916), one
search at a time per core, recording when each depth finished.

`scripts/time-v3/replay.py` replays the time rules over those depths, for plans
of 40 ms to 1 s: stop after a depth if past soft, or if the next depth is
predicted not to fit; a depth that runs past hard is cut off and its time lost.
Each rule's soft limit is set so it uses the same total time as today's rules
(1.31 × the plan), then they're compared by the depth they finish:

| Hard limit | Prediction | Soft | Depth finished | Cut off |
|---|---|---:|---:|---:|
| 3.0 (now) | mean growth from depth 1 (now) | 1.60 | 12.350 | 3.3% |
| 3.0 | last step only | 1.63 | 12.286 | 3.9% |
| 3.0 | last 3 steps | 1.54 | 12.338 | 3.4% |
| 3.0 | larger of now and last step | 1.72 | 12.307 | 3.7% |
| 2.5 | now | 1.63 | 12.394 | 5.9% |
| **2.0** | **now** | **1.69** | **12.421** | **12.5%** |
| 1.8 | now | 1.74 | 12.422 | 18.7% |
| 1.6 | now | 1.84 | 12.386 | 31.9% |

- **The prediction is fine:** none of the other three does better.
- **A lower hard limit helps,** down to about 2: more depths are cut off, but
  the time saved finishes more depths elsewhere. Below 1.8 it gets worse.

These searches start with an empty hash table; in games it is warm, which is
probably why games reach the hard limit more often (6.4% vs 3.3%).

## The change

`HARD_LIMIT_MULTIPLIER` 3 → 2. The soft limit stays at 1.6, so this is one
change, and the SPRT measures it. Any single move now takes at most 2 plans:
on that Lichess move, about 25 s instead of 37 s.
