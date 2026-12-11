# NNUE v1.1: how it was made, bugs fixed, and what we learned

Net v1.1 is SoberChess's first neural-network evaluation trained on a GPU. It
starts from random weights and learns only from SoberChess's own self-play
positions: no pretrained network, no outside games or positions.

Everything needed to check or redo it is in the GitHub release
`data-nnue-v1.1`: the packed training data, the raw files it came from, the
network, its training log and a check file. The data card is in
[DATA.md](DATA.md).

**Status (2026-12-11):** trained, verified to evaluate exactly as the trainer
does in the engine (PR #33, `EvalFile`), and **+83.4 ± 21.7 Elo stronger than
the hand-written evaluation** (SPRT passed, 836 games).

## The method

### 1. Data

Self-play games from `sober-chess datagen`: 8 random opening moves, then the
engine plays both sides at 5,000 nodes a move. Each quiet position is saved
with the search score and the game's result. Fourteen files, from four builds
of the engine, 23.7 million lines in all (table in [DATA.md](DATA.md)).

### 2. Checking the data

Before training, a script checked every line of every file:

| Check | Result |
|---|---|
| Lines in the right format (`FEN \| score \| result`) | all 23.7M |
| Legal-looking positions (8×8 board, one king each, sane castling and en passant, no pawns on the back ranks) | all |
| Files cut off mid-write | none |
| When the score says one side is clearly winning (over 3 pawns), did that side win? | 97.7–99.2% of the time, per file |
| Positions repeated across files | **43% of lines** (see bug 1) |
| White wins / draws / Black wins | about 45% / 22% / 33% (see limitation 5) |

### 3. Packing

`trainer/prep_data.py` reads the files in order and keeps each position the
first time it appears (same pieces, side to move, castling and en passant).
Result: **13,506,158 unique positions**, 10,189,517 repeats dropped, no bad
lines. Each is stored as a 68-byte record, so the file loads straight into
arrays.

### 4. Network

The same design as the engine's `src/nnue.rs`:

```text
768 inputs per point of view (ours/theirs × 6 piece kinds × 64 squares)
  → 128 hidden values, twice (side to move's view, other side's view)
  → clipped ReLU, clamp to [0, 1]
  → 1 output (centipawns, for the side to move)
```

### 5. Training

`trainer/train.py` (PyTorch), on a free Google Colab **T4 GPU**:

| Setting | Value | origin |
|---|---|---|
| Starting weights | random (first layer ±0.15, hidden biases 0.5, output ±1/√256) | derived / guess, as the CPU trainer |
| Target | ½ · game result + ½ · sigmoid(search score / scale) | guess |
| scale | 178.6, fitted to our search scores and results | measured |
| Loss | squared error of sigmoid(output) against the target | algorithm |
| Optimiser | Adam, learning rate 0.001, β 0.9 / 0.999 | copied (Adam paper defaults) |
| Batch | 16,384 | guess |
| Validation | last 10% of the packed file, never trained on | guess |
| Rounds (epochs) | 30, keeping the one with the lowest validation error | guess |

It took **about 7 minutes** (13 seconds a round). The best round was **6**,
with validation error **0.02702**:

| Round | Training error | Validation error |
|---|---|---|
| 1 | 0.04380 | 0.02875 |
| 6 | 0.02822 | **0.02702** (kept) |
| 30 | 0.02604 | 0.02798 |

### 6. Converting to integers

The engine uses 16-bit integer weights. The scales are derived from the
trained weights so no sum can overflow: `qa` = 1519, `qb` = 407. Rounding
changed the evaluation by **0.53 centipawns** on average.

### 7. Checking the engine agrees

The trainer writes `sober.nnue.check`: 200 held-back positions with the
evaluation the trainer computes from the integer weights. The engine loads
`sober.nnue` and evaluates the same positions: **all 200 match exactly.** In
debug builds the engine also checks every evaluation during search against a
sum from scratch; searches of tricky positions (castling, en passant,
promotions, null moves) found no difference.

### 8. Strength

SPRT, net v1.1 vs the hand-written evaluation: the same build (PR #33), one
side with `EvalFile`, 8+0.08, our usual settings, gain bounds [0, 5].

| | |
|---|---|
| Games | 836 (W 420, L 223, D 193) |
| **Elo** | **+83.44 ± 21.68** |
| Pentanomial [0, 0.5, 1, 1.5, 2] | 34, 52, 124, 99, 109 |
| LLR | 2.95: **passed** |

On the main test VM, 16 games at a time; 0 losses on time. A laptop run of
the same match agreed (+76.5 ± 35.4, 300 games). The net searches at about
62% of the hand-written evaluation's speed (no SIMD yet) and still wins
clearly: it evaluates that much better.

## Bugs, limitations and lessons

We'd rather publish these than hide them.

### Bugs found and fixed

**1. A seeding bug made 43% of the data repeats.** Each `datagen` thread
seeded its random openings with `seed XOR (thread + 1)`. Neighbouring seeds
therefore shared streams on different threads (seed 3000001's thread 0 got
the same stream as seed 3000003's thread 2), and the same build played the
same games again. Seeds 3000004 and 3000006 added only about 1,550 new
positions each out of 2.3 million: roughly **5 hours of laptop time wasted**.
Found by the data check; fixed on the `datagen-master` branch (commit
`c24e812`) by scrambling the seed before mixing in the thread number, with a
test that 64 seeds × 64 threads give 4,096 different streams. The repeats
were removed before training, so the net never saw a position twice.

**2. The trainer first read the board upside down.** The data numbers squares
from a1 = 0; the engine numbers them from a8 = 0. The first trainer mixed the
two, so every position was learned flipped. The engine-vs-trainer check
caught it on a tiny test net (0 of 200 matching), before any real training.
This is why that check exists.

**3. The first Colab run crashed.** The trainer turned 13.5M positions into
several 64-bit arrays at once, about 17 GB, more than Colab's 12 GB of RAM.
Fixed by loading in chunks into 16-bit arrays: 3.5 GB peak.

### Known limitations (not fixed yet)

**4. The data comes from four different builds, two evaluations.** Our rule
is to generate training data with the current master's search. This set
mixes four builds made as the search improved, and the scores come from two
different evaluations: a Texel-tuned one (fitted from zero on our data) and
master's hand-written one, **which still has some copied tables** (see
[ORIGINS.md](ORIGINS.md)). The game results are real outcomes either way,
but half of each training target is a score from those evaluations. The
next data set should come from one build: the current master.

**5. The random openings are unbalanced.** Eight random moves often hand one
side a large advantage, and White moves first: White won 45% of positions,
Black 33%. The average score is ±3.5 to 4.6 pawns, because many games are
lopsided and played out to mate. That could teach the net a bias towards
White. Not fixed for v1.1; planned in TODO.md: keep a random opening only if
the engine scores it as roughly equal.

**6. The validation set isn't fully independent.** No position appears in
both training and validation, but the held-back tenth comes from the newest
files, whose games share openings (and the seeding bug's repeated games)
with older files. The validation error may be a little optimistic.

### Lessons

**7. The data was checked too late.** About 20 million positions were
generated over a day before anyone counted repeats. A check after the first
two files would have caught the seeding bug (1) at once. From now on: check each new
data set before generating more.

**8. Where each file came from wasn't written down.** The generator build of
each file had to be pieced together afterwards from scripts and logs. From
now on: a small notes file next to each data file (command, commit, date,
machine).

**9. Most of the training rounds were wasted.** Validation error was lowest
at round 6 and rose after, while training error kept falling: the net was
memorising, not learning. Keeping the best round protected the result, but
rounds 7–30 did nothing useful. It also suggests the data is too small or
too repetitive for this net: more varied data should help more than more
rounds.

**10. Process mistakes along the way.** Two from running the machines, not
from the data:
- a test was left running on the small cloud VM next to system updates, and
  the VM stopped responding for about 15 minutes;
- a stop command matched its own shell and killed it.
Neither affected the data or the net.

## Redo it

```sh
gh release download data-nnue-v1.1 -R anirban6996/SoberChess
sha256sum -c data-nnue-v1.1.sha256
gunzip v1.1-data.bin.gz
python3 trainer/train.py v1.1-data.bin --out sober.nnue --hidden 128 --epochs 30
```

Or open `trainer/train_colab.ipynb` in Colab (T4 GPU). A GPU's floating-point
results vary slightly from run to run, so expect a very similar net, not the
same bytes. To check any net against the engine:

```text
setoption name EvalFile value sober.nnue
position fen <a FEN from sober.nnue.check>
eval        → "NNUE eval (side to move): <cp>", which must equal the file's number
```
