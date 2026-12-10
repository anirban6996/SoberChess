# Cloud VM log

What was run on the cloud VM that does SoberChess's long jobs (self-play data,
tuning, big SPRT matches), and what came out. Newest entries at the bottom.

The machine is called by its SSH alias, `soberchess-vm`. Its address, instance
ID and account details are deliberately left out: this repo is public.

## The machine

| | |
|---|---|
| Provider | Oracle Cloud, trial credit |
| Shape | VM.Standard.E5.Flex, on-demand, not burstable |
| CPU | AMD EPYC 9J14 (Zen 4), 8 cores / 16 threads |
| Memory | 32 GB |
| Disk | default boot volume (46.6 GB) |
| OS | Ubuntu 26.04 |
| Access | SSH as `ubuntu`, with a key used only for this VM |

Chosen over the free ARM shapes because the trial credit pays for real cores,
and x86 matches the development laptop. The trial allowed at most 13 E5 cores,
so 8 were taken. Costs roughly $10 a day while running: stop it when idle.

## How code gets there

Copied, not pushed: branches don't have to be on GitHub to be run.

```sh
tar --exclude=./target --exclude=./lab/target --exclude=./.elo --exclude=./.git \
    --exclude=./data --exclude='__pycache__' --exclude=./.codetrace -czf - . \
  | ssh soberchess-vm 'rm -rf SoberChess && mkdir SoberChess && tar -xzf - -C SoberChess'
ssh soberchess-vm 'SoberChess/scripts/vm-setup.sh'
```

Long jobs run inside `tmux` on the VM, so they survive a dropped connection.

## Log

### 2026-12-10

**Setup** (`scripts/vm-setup.sh`, from branch `texel`):

- Installed build tools, Rust 1.100.1 (rustup, stable), fastchess alpha 1.8.3
  (built from source).
- Built SoberChess. `bench`: 3,965,088 nodes (same as the laptop, so same
  engine), 2,514,323 nodes/s (the laptop does about 0.7–0.75 M/s).
- `datagen`, 100 games on 16 threads: about 4,560 positions/s.

**Texel data run:**

```sh
tmux new-session -d -s datagen \
  "target/release/sober-chess datagen 25000 data/texel-25k.txt threads=16 seed=20261210 2> data/texel-25k.log"
```

Started 07:39 UTC. Expected about 1.9 million positions in about 7 minutes.

Finished 07:45 UTC: 25,000 games, **1,832,170 positions**, 118 MB
(22 MB gzipped), about 4,930 positions/s. Copied to the laptop as
`data/texel-25k.txt`; SHA-256 `1d8f360f…b8de13` matches on both machines.

**System updates:** `apt-get upgrade` (98 pending, 88 of them security
updates), then a reboot. Back in under a minute at the same address, no
restart pending.

**Code copied again, now with `.git`** (2 MB), so `scripts/sprt.sh` can
build earlier versions on the VM.

**Texel tuning** (16 threads, 3,000 epochs, about 29 s):

```sh
target/release/sober-chess tune data/texel-25k.txt out=data/weights-texel-25k.rs epochs=3000 threads=16
```

| | Training error | Validation error |
|---|---|---|
| Previous weights (`start=current epochs=0`) | 0.1238 | 0.1225 |
| Tuned from zero | 0.1193 | **0.1204** |

Scale 172.8 cp; 1,608,874 training and 178,763 validation positions
(44,533 pawnless ones skipped). Re-run after adding the material
normalisation (same errors). Committed as `9be49f3`.

**SPRT: tuned weights vs previous** (started 07:51 UTC, in `tmux` session
`sprt-texel`):

```sh
CONCURRENCY=8 scripts/sprt.sh HEAD~1      # new 9be49f3 vs base 82260eb, gain [0, 5], 8+0.08
```

Bench: base 3,965,088 nodes, new 4,291,741.

Note: `texel` was later rebased onto `master` (after PRs #10 and #11), so
the commits tested here are now `b0604bc` (tuned weights) and `d5c1dda`
(previous weights), with identical contents.

**Queued: time-management v2 SPRT** (08:17 UTC, `tmux` session
`queue-time`). A second copy of the repo, `~/SoberChess-time`, on branch
`time-management` at `5daada1` (the 1.6x plan). The session waits for
`sprt-texel` to end, then runs:

```sh
CONCURRENCY=8 scripts/sprt.sh master 2>&1 | tee ~/queue/sprt-time-v2.log
```

### 2026-12-10: overnight queue

The earlier `queue-time` session is replaced by one queue,
`~/queue/overnight.sh` (tmux session `overnight`, started 10:04 UTC). Jobs
run one after another, 8 games at a time (one per physical core), each in
its own copy of the repo under `~/jobs/<name>` at the branch shown. A job
over its time limit gets Ctrl-C, which saves fastchess's state for a later
resume. Summary: `~/queue/overnight.log`; full output: `~/queue/<name>.log`.

| Order | Job | Branch | Command | Limit |
|---|---|---|---|---|
| 0 | tuned weights (already running) | `texel` | paused at 12:00 UTC if undecided | — |
| 1 | `null-move` | `null-move` | `scripts/sprt.sh master` | 2 h |
| 2 | `lmr` | `lmr` | `scripts/sprt.sh null-move` | 2 h |
| 3 | `nnue-vs-hce` | `nnue` | `NEW_OPTIONS="option.EvalFile=…/nnue-local-2.bin" scripts/sprt.sh HEAD` | 2 h |
| 4 | `lazy-smp` | `lazy-smp` | `scripts/sprt.sh --nonreg master` | 3 h |
| 5 | `time-v2` | `time-management` | `scripts/sprt.sh master` | 3 h |
| 6 | `datagen` | `nnue` | `datagen 300000 data/selfplay-300k.txt threads=16 seed=2` | 3 h |

**Queue 2** (tmux `queue2`, started 10:52 UTC; waits for `overnight` to
finish). The shared `log`/`run` helpers moved to `~/queue/lib.sh`. Each
search improvement is stacked on the one before and tested against it,
then the whole stack against `master`, 2 h limit each:

| Job | Branch | Base |
|---|---|---|
| `rfp` | `rfp` (reverse futility pruning) | `lmr` |
| `aspiration` | `aspiration` | `rfp` |
| `futility` | `futility` | `aspiration` |
| `lmp` | `lmp` (late move pruning) | `futility` |
| `see` | `see` (static exchange evaluation) | `lmp` |
| `stack` | `see` | `master` |

**Queue 3** (tmux `queue3`, started 10:54 UTC; waits for `queue2`):
`tt-replace` (depth- and generation-preferred table replacement) vs
`lazy-smp`, 2 h limit.

**Queue 4** (tmux `queue4`, started 11:09 UTC; waits for `queue3`):
`search-unmake` (the search on make/unmake) vs `see`, non-regression,
3 h limit. It searches the identical tree, so only speed can change.
Restarted 11:43 UTC (still waiting) at the newer `search-unmake` tip
f664906: also the 3-byte `Move`, stack move lists, the debug board check,
and a new last job, `positions` (scripts/positions.py on the anti-engine
suite, 1 h limit).

**Queue 5** (tmux `queue5`, started 11:49 UTC; waits for `queue4`), all on
`lazy-smp`, one game at a time so each engine gets its threads:

| Job | What | Limit |
|---|---|---|
| `smt-nps` | nodes/s from the start position with 1, 8 and 16 threads | 1 h |
| `smt-8v1` | SPRT, 8 threads vs 1, bounds [0, 50] | 1 h |
| `smt-16v8` | SPRT, 16 threads (both hardware threads per core, SMT) vs 8, bounds [0, 15] | 3 h |

SMT is on at the VM level (8 cores x 2 threads). These measure whether the
engine gains from the second thread of each core.

**12:00 UTC.** The tuned-weights SPRT (`sprt-texel`) stopped at its 5,000
game limit: +3.96 +/- 8.77 Elo, LLR 0.38 (13%), undecided. The overnight
queue then started `null-move`.

**Queue 6** (tmux `queue6`, started 12:04 UTC; waits for `queue5`), on
`magic` (34158e5, magic bitboards on top of `search-unmake`):

| Job | What | Limit |
|---|---|---|
| `magic-nps` | Kiwipete depth 13 nodes/s, ray walk vs magic, 3 runs each | 1 h |
| `magic` | SPRT vs `search-unmake`, gain bounds [0, 5] | 3 h |

**12:23 UTC. Rating of the latest code.** Copied the Stockfish 19 binary
from the laptop to `~/stockfish` (no download on the VM). New tmux
`queue-elo` waits for the first overnight queue, then runs `elo.sh` on
`uci-go` (d7e8388: the whole search stack, make/unmake, magic bitboards):
Stockfish UCI_Elo 2300, 2500 and 2700, 50 game pairs each, 8 games at a
time, 2 h limit. The job uses `elo.sh` from `nnue` (the clean-tree fix and
SOBER_OPTIONS). `queue2` was restarted (it was only waiting) so it now
waits for both `overnight` and `queue-elo`.

## Second VM: `ocivm2` (2026-12-10, 16:04 UTC)

The user created a second instance for data generation. It turned out to be
Oracle's Always Free micro shape: 2 threads, 1 GB memory, AMD EPYC 7551,
Ubuntu 26.04 (`ssh ocivm2`; key `~/.ssh/oci_vm2`, loaded by `agent-up.sh`).
No build tools installed: the `nnue` branch binary (f113d92) was copied over
from the main VM. `bench` runs at about 0.6M nodes/s on one thread, against
2.6M on the main VM while it was busy.

Started in tmux `datagen`: `sober-chess datagen 20000
data/micro-20k-seed1000003.txt threads=2 seed=1000003`. The seed differs
from the main VM's (2), so the openings and games don't repeat.

**22:50 IST (17:20 UTC). Data from the newer search.** New branch
`datagen-master` (054f6bf) = `master` (with null move and LMR, both passed)
plus the `datagen` command. The main VM's queued 300k-game run
(`jobs/datagen`, not started yet) was swapped to this branch, so its
positions are labelled by the stronger search. Same command, seed 2. The
laptop's remaining chunks switched too (seeds 3000001-3000005). The micro
VM and the laptop's first chunk keep the older `nnue`-branch search.
