"""Train a SoberChess NNUE on a GPU, from random weights.

    python3 train.py data.bin [--out sober.nnue] [--hidden 128] [--epochs 30]
                    [--batch 16384] [--lr 0.001] [--result-weight 0.25] [--seed 1]
                    [--buckets 1] [--king-buckets 1]

The GPU twin of `sober-chess nnue-train` (src/nnue_train.rs): the same network,
starting weights, scale fit, target, loss, optimiser and conversion to integers,
so it writes the same file format (src/nnue.rs, "SBNN" version 1; version 2
with --buckets above 1) and the
engine loads it with `setoption name EvalFile value sober.nnue`. Data comes from
prep_data.py (our own self-play only).

Differences from the CPU trainer, both to use the GPU's speed:
- more epochs by default (30 instead of 10), keeping the epoch with the lowest
  validation error rather than the last;
- PyTorch's Adam (same formula and defaults as nnue_train.rs).

The network, for a position with side to move `us`:
    768 inputs per point of view -> H hidden, clipped ReLU to [0, 1], twice
    (ours, theirs) -> 1 output in units of `scale` centipawns.
With --buckets B there are B output layers instead of one, and each position
uses the one for its number of pieces (nnue.rs's `bucket`): the hidden layer
is shared, the weighing of it differs between the opening and the endgame.
With --king-buckets K each side's view uses one of K sets of first-layer
weights, picked by where its own king is (nnue.rs, `Network::view`), and a
king on the e-h files sees the board flipped left to right. The K sets train
on top of one shared set (a "factoriser"), so the net starts out as the plain
one and each set learns only what is different near its king.
"""
import argparse, math, struct, time

import numpy as np
import torch

INPUTS = 768
PAD = 768
MAGIC = b'SBNN'
VERSION_ONE_OUTPUT, VERSION_BUCKETS, VERSION_KING_BUCKETS = 1, 2, 3
RECORD = np.dtype([('pieces', '<u2', 32), ('score', '<i2'), ('result', 'u1'), ('stm', 'u1')])

# All as in src/nnue_train.rs (see the origin notes there).
VALIDATION_SHARE = 10
INIT_FIRST_LAYER = 0.15
INIT_HIDDEN_BIAS = 0.5


class KingLayout:
    """Which first-layer set each king square uses, as written into the net
    file. Squares are the engine's (a8 = 0 .. h1 = 63), as the king's own side
    sees them: rank 1 is the bottom row, 56..63.

    `table[king, i]` turns input `i` (theirs*384 + kind*64 + square, as seen
    from that side) into the net's input for that king, so the inputs are
    worked out the same way here, in train_big.py and in the engine."""

    def __init__(self, king_buckets):
        if king_buckets == 1:
            self.mirror, self.map = False, [0] * 64
        elif king_buckets == 8:
            # origin: guess, to be measured — the king spends most of the game
            # on its first two ranks, so those get a bucket each, then ranks
            # 3-4 and 5-8; times the a-b and c-d files (e-h mirror onto them).
            rank_zone = lambda rank: min(rank, 2) if rank < 2 else (2 if rank < 4 else 3)
            file_zone = lambda file: min(file, 7 - file) // 2
            self.mirror = True
            self.map = [rank_zone(7 - k // 8) * 2 + file_zone(k % 8) for k in range(64)]
        else:
            raise SystemExit('--king-buckets: 1 or 8')
        self.buckets = king_buckets
        self.inputs = king_buckets * INPUTS
        self.pad = self.inputs  # the zero row for empty piece slots
        base = np.arange(INPUTS)
        square, rest = base % 64, base - base % 64
        flips = [7 if self.mirror and k % 8 >= 4 else 0 for k in range(64)]
        self.table = np.stack([self.map[k] * INPUTS + rest + (square ^ flips[k]) for k in range(64)]).astype(np.int64)

    def header(self):
        """The version 3 header fields after the output buckets."""
        return struct.pack('<II', self.buckets, int(self.mirror)) + bytes(self.map)


def load(path, layout=None):
    """The records as network inputs, in 16-bit arrays (the indices fit), worked
    out a chunk at a time so even tens of millions of positions fit in a
    Colab machine's memory."""
    data = np.memmap(path, dtype=RECORD, mode='r')
    n = len(data)
    ours = np.empty((n, 32), np.int16)
    theirs = np.empty((n, 32), np.int16)
    for start in range(0, n, 1_000_000):
        chunk = data[start:start + 1_000_000]
        pieces = chunk['pieces'].astype(np.int32)
        colour, rest = pieces // 384, pieces % 384
        kind, square = rest // 64, rest % 64
        # The engine numbers squares a8 = 0 .. h1 = 63 (board.rs); the data a1 = 0.
        engine_square = square ^ 56
        # Inputs as nnue.rs's `View::input`: theirs*384 + kind*64 + square,
        # with the ranks mirrored for Black's view, then through the king
        # layout's table for that side's king.
        empty = pieces == PAD
        king = lambda c: np.where(~empty & (colour == c) & (kind == 5), engine_square, 0).max(1)[:, None]
        white = colour * 384 + kind * 64 + engine_square
        black = (1 - colour) * 384 + kind * 64 + (engine_square ^ 56)
        layout = layout or KingLayout(1)
        white = np.where(empty, layout.pad, layout.table[king(0), white])
        black = np.where(empty, layout.pad, layout.table[king(1) ^ 56, black])
        black_to_move = chunk['stm'].astype(bool)[:, None]
        ours[start:start + len(chunk)] = np.where(black_to_move, black, white)
        theirs[start:start + len(chunk)] = np.where(black_to_move, white, black)
    score = data['score'].astype(np.float64)
    result = data['result'].astype(np.float64) / 2
    stm = data['stm'].astype(bool)  # True = Black to move
    count = (data['pieces'] != PAD).sum(1)  # pieces on the board, kings included
    return ours, theirs, score, result, stm, data['pieces'], count


def bucket_of(count, buckets):
    """nnue.rs's Network::bucket: the 32 piece counts split evenly."""
    return np.minimum((np.maximum(count, 1) - 1) * buckets // 32, buckets - 1)


def fit_scale(score, result):
    """Golden-section search on log(scale), as tune.rs's fit_scale."""
    s = torch.tensor(score, dtype=torch.float64)
    r = torch.tensor(result, dtype=torch.float64)
    err = lambda scale: ((r - torch.sigmoid(s / scale)) ** 2).sum().item()
    ratio = (math.sqrt(5) - 1) / 2
    lo, hi = 0.0, math.log(10_000)
    while hi - lo > 1e-4:
        a = hi - ratio * (hi - lo)
        b = lo + ratio * (hi - lo)
        if err(math.exp(a)) < err(math.exp(b)):
            hi = b
        else:
            lo = a
    return math.exp((lo + hi) / 2)


def split_mix(state):
    """The engine's split_mix (zobrist.rs): returns (new state, value)."""
    mask = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & mask
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return state, z ^ (z >> 31)


class Net(torch.nn.Module):
    def __init__(self, hidden, seed, buckets=1, layout=None):
        super().__init__()
        self.hidden = hidden
        self.buckets = buckets
        self.layout = layout or KingLayout(1)
        pad = self.layout.pad
        # One row per input, plus a zero row for empty piece slots.
        self.w1 = torch.nn.Embedding(self.layout.inputs + 1, hidden, padding_idx=pad)
        # With king buckets, the shared set every bucket adds to (one row per
        # input of a single bucket); merged into each bucket when quantised.
        self.factor = torch.nn.Embedding(INPUTS + 1, hidden, padding_idx=INPUTS) if self.layout.buckets > 1 else None
        self.b1 = torch.nn.Parameter(torch.full((hidden,), INIT_HIDDEN_BIAS))
        self.w2 = torch.nn.Parameter(torch.empty(buckets, 2 * hidden))
        self.b2 = torch.nn.Parameter(torch.zeros(buckets))
        # Starting weights: the same random sequence as Model::random (with
        # one bucket exactly; more buckets continue the sequence).
        state, values = seed, []
        for _ in range(INPUTS * hidden + buckets * 2 * hidden):
            state, v = split_mix(state)
            values.append((v >> 11) / float(1 << 53) * 2 - 1)
        values = np.array(values, dtype=np.float32)
        with torch.no_grad():
            first = torch.from_numpy(values[:INPUTS * hidden] * INIT_FIRST_LAYER).view(INPUTS, hidden)
            if self.factor is None:
                self.w1.weight[:INPUTS] = first
            else:
                # Every bucket starts as the shared set: the plain net's start.
                self.w1.weight.zero_()
                self.factor.weight[:INPUTS] = first
                self.factor.weight[INPUTS] = 0
            self.w1.weight[pad] = 0
            init_output = 1 / math.sqrt(2 * hidden)
            self.w2.copy_(torch.from_numpy(values[INPUTS * hidden:] * init_output).view(buckets, 2 * hidden))

    def first_layer(self, inputs):
        inputs = inputs.long()
        sums = self.w1(inputs).sum(1)
        if self.factor is not None:
            shared = torch.where(inputs == self.layout.pad, INPUTS, inputs % INPUTS)
            sums = sums + self.factor(shared).sum(1)
        return (sums + self.b1).clamp(0, 1)

    def merged_w1(self):
        """The first layer as the engine runs it: each bucket plus the shared set."""
        w1 = self.w1.weight[:self.layout.inputs]
        if self.factor is not None:
            w1 = w1 + self.factor.weight[:INPUTS].repeat(self.layout.buckets, 1)
        return w1

    def forward(self, ours, theirs, bucket):
        h = self.hidden
        a = self.first_layer(ours)
        b = self.first_layer(theirs)
        if self.buckets == 1:
            # The single-output sum exactly as before buckets, so a one-bucket
            # net trains to the same numbers bit for bit (on the CPU).
            return a @ self.w2[0, :h] + b @ self.w2[0, h:] + self.b2[0]
        w = self.w2[bucket.long()]  # each position's own output layer
        return (a * w[:, :h]).sum(1) + (b * w[:, h:]).sum(1) + self.b2[bucket.long()]


def round_away(x):
    """Rust's f32::round: halves away from zero (numpy rounds them to even)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantise(net, scale):
    """As nnue_train.rs's quantise: qa from the largest possible hidden sum,
    qb from the largest output weight, both as large as i16 allows."""
    w1 = net.merged_w1().detach().cpu().double().numpy()
    b1 = net.b1.detach().cpu().double().numpy()
    w2 = net.w2.detach().cpu().double().numpy().reshape(-1)  # bucket by bucket
    b2 = net.b2.detach().cpu().double().numpy()
    top32 = -np.sort(-np.abs(w1), axis=0)[:32].sum(0)
    largest_sum = max(1.0, float((np.abs(b1) + top32).max()))
    qa = int(min(max(math.floor(32767 / largest_sum), 1), 32767))
    w2_cp = w2 * scale
    largest_w2 = max(1e-6, float(np.abs(w2_cp).max()))
    qb = max(int(math.floor(32767 / largest_w2)), 1)
    return {
        'hidden': net.hidden, 'buckets': net.buckets, 'qa': qa, 'qb': qb, 'layout': net.layout,
        'w1': round_away(w1 * qa).astype(np.int16),
        'b1': round_away(b1 * qa).astype(np.int16),
        'w2': round_away(w2_cp * qb).astype(np.int16),
        'b2': round_away(b2 * scale * qa * qb).astype(np.int64),
    }


def to_bytes(q):
    """The oldest version that holds the net, so older engines load what they
    can run: 1 for one output, 2 for output buckets, 3 for king buckets."""
    layout = q['layout']
    if layout.buckets > 1 or layout.mirror:
        out = MAGIC + struct.pack('<IIiiI', VERSION_KING_BUCKETS, q['hidden'], q['qa'], q['qb'], q['buckets'])
        out += layout.header()
    elif q['buckets'] == 1:
        out = MAGIC + struct.pack('<IIii', VERSION_ONE_OUTPUT, q['hidden'], q['qa'], q['qb'])
    else:
        out = MAGIC + struct.pack('<IIiiI', VERSION_BUCKETS, q['hidden'], q['qa'], q['qb'], q['buckets'])
    out += q['w1'].astype('<i2').tobytes() + q['b1'].astype('<i2').tobytes() + q['w2'].astype('<i2').tobytes()
    return out + q['b2'].astype('<i8').tobytes()


def integer_eval(q, ours, theirs, bucket):
    """The engine's Network::evaluate, in numpy, for checking: centipawns for
    the side to move."""
    ours, theirs = ours.astype(np.int64), theirs.astype(np.int64)
    w1 = np.vstack([q['w1'].astype(np.int64), np.zeros((1, q['hidden']), np.int64)])
    h, qa = q['hidden'], q['qa']
    a = np.clip(w1[ours].sum(1) + q['b1'], 0, qa)
    b = np.clip(w1[theirs].sum(1) + q['b1'], 0, qa)
    w2 = q['w2'].astype(np.int64).reshape(q['buckets'], 2 * h)[bucket]
    total = q['b2'][bucket] + (a * w2[:, :h]).sum(1) + (b * w2[:, h:]).sum(1)
    d = qa * q['qb']
    return np.sign(total) * (np.abs(total) // d)  # Rust's / truncates toward zero


def to_fen(codes, black_to_move):
    """A FEN for one record (no castling or en passant: the evaluation ignores them)."""
    grid = [''] * 64
    for c in codes:
        if c != PAD:
            colour, kind, square = c // 384, (c % 384) // 64, c % 64
            grid[square] = 'PNBRQK'[kind] if colour == 0 else 'pnbrqk'[kind]
    ranks = []
    for rank in range(7, -1, -1):
        row, empty = '', 0
        for file in range(8):
            piece = grid[rank * 8 + file]
            if piece:
                row += (str(empty) if empty else '') + piece
                empty = 0
            else:
                empty += 1
        ranks.append(row + (str(empty) if empty else ''))
    return '/'.join(ranks) + (' b' if black_to_move else ' w') + ' - - 0 1'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data')
    p.add_argument('--out', default='sober.nnue')
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=16384)
    p.add_argument('--lr', type=float, default=0.001)
    # Share of each target that is the game result; the rest is the search score.
    # origin: measured — 0.25 beat 0.5 by about 100 Elo on the v2.0 data (docs/NNUE-V2.0.md).
    p.add_argument('--result-weight', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=1)
    # Output layers, picked by the number of pieces on the board. 1 = one
    # output (net v2.0 and before).
    # origin: setting — 8 is the v2.1 experiment (4 piece counts per bucket).
    p.add_argument('--buckets', type=int, default=1)
    # First-layer sets by king square: 1 = none (net v2.1 and before), 8 = the
    # mirrored layout in KingLayout.
    p.add_argument('--king-buckets', type=int, default=1)
    args = p.parse_args()
    layout = KingLayout(args.king_buckets)
    assert 1 <= args.buckets <= 31, 'buckets: 1 to 31 (nnue.rs MAX_BUCKETS)'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}')

    ours, theirs, score, result, stm, pieces, count = load(args.data, layout)
    bucket = bucket_of(count, args.buckets)
    n = len(score)
    cut = n - n // VALIDATION_SHARE
    print(f'{cut} training positions, {n - cut} for validation')
    scale = fit_scale(score[:cut], result[:cut])
    print(f'scale {scale:.1f} (fitted to our search scores)')

    # Targets from the side to move's view.
    s_stm = np.where(stm, -score, score)
    r_stm = np.where(stm, 1 - result, result)
    target = args.result_weight * r_stm + (1 - args.result_weight) / (1 + np.exp(-s_stm / scale))

    # Inputs stay 16-bit on the GPU too; each batch is widened when used.
    g = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x)).to(device=device, dtype=dt)
    t_ours, t_theirs = g(ours[:cut], torch.int16), g(theirs[:cut], torch.int16)
    t_target = g(target[:cut], torch.float32)
    t_bucket = g(bucket[:cut], torch.int8)
    v_ours, v_theirs = g(ours[cut:], torch.int16), g(theirs[cut:], torch.int16)
    v_target = g(target[cut:], torch.float32)
    v_bucket = g(bucket[cut:], torch.int8)
    if args.buckets > 1:
        per = np.bincount(bucket, minlength=args.buckets)
        print('positions per bucket (fewest pieces first): ' + ', '.join(str(int(x)) for x in per))

    torch.manual_seed(args.seed)
    net = Net(args.hidden, args.seed, args.buckets, layout).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    def error(o, t, k, y):
        with torch.no_grad():
            total = 0.0
            for i in range(0, len(y), 65536):
                j = slice(i, i + 65536)
                total += ((torch.sigmoid(net(o[j], t[j], k[j])) - y[j]) ** 2).sum().item()
            return total / len(y)

    best, best_state, log = float('inf'), None, []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        order = torch.randperm(cut, device=device)
        train_total = 0.0
        for i in range(0, cut, args.batch):
            idx = order[i:i + args.batch]
            loss = ((torch.sigmoid(net(t_ours[idx], t_theirs[idx], t_bucket[idx])) - t_target[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_total += loss.item() * len(idx)
        val = error(v_ours, v_theirs, v_bucket, v_target)
        mark = ''
        if val < best:
            best, mark = val, '  (best)'
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        line = f'epoch {epoch:3}: training error {train_total / cut:.6f}, validation error {val:.6f}{mark} ({time.time() - started:.0f}s)'
        print(line, flush=True)
        log.append(line)

    net.load_state_dict(best_state)
    q = quantise(net, scale)
    with torch.no_grad():
        k = min(10_000, n - cut)
        float_cp = net(v_ours[:k], v_theirs[:k], v_bucket[:k]).double().cpu().numpy() * scale
    int_cp = integer_eval(q, ours[cut:cut + k], theirs[cut:cut + k], bucket[cut:cut + k])
    rounding = float(np.abs(float_cp - int_cp).mean())
    print(f'quantised: qa {q["qa"]}, qb {q["qb"]}; mean difference from the float network {rounding:.2f} cp')

    with open(args.out, 'wb') as f:
        f.write(to_bytes(q))
    # Sample positions with the integer evaluation, so the engine can be checked
    # against this file: one line per position, "FEN | centipawns for the side to move".
    with open(args.out + '.check', 'w') as f:
        for j in range(200):
            f.write(f'{to_fen(pieces[cut + j], stm[cut + j])} | {int(int_cp[j])}\n')
    with open(args.out + '.txt', 'w') as f:
        f.write('SoberChess NNUE, trained from random weights by trainer/train.py (GPU).\n'
                f'data: {args.data} ({n} positions)\nhidden: {args.hidden}\nbuckets: {args.buckets}\n'
                f'king buckets: {args.king_buckets}\nepochs: {args.epochs} '
                f'(kept the best by validation error: {best:.6f})\nbatch: {args.batch}\n'
                f'learning rate: {args.lr}\nresult weight: {args.result_weight}\nseed: {args.seed}\n'
                f'scale: {scale:.1f}\nqa: {q["qa"]}, qb: {q["qb"]}\n'
                f'mean quantisation difference: {rounding:.2f} cp\ndevice: {device}\n\n' + '\n'.join(log) + '\n')
    print(f'wrote {args.out}, {args.out}.txt and {args.out}.check')


if __name__ == '__main__':
    main()
