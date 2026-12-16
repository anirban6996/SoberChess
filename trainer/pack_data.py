"""Pack `sober-chess datagen` text into shuffled shards for train_big.py.

    python3 pack_data.py outdir --shards 64 --validation val.txt.gz train1.txt.gz ...

Made for data that doesn't fit in memory. Each position goes to the shard picked
by a hash of its board and side to move, so every shard is a random sample of
all the games, and all copies of a position meet in one shard. Then each shard
is loaded alone, repeats are dropped, and it is shuffled. Training positions
that also occur in the validation files are dropped too.

Only what the network sees counts as the position: two that differ just in
castling rights, en passant or move clocks are the same one here.

Record, 28 bytes, little-endian:
    u64       occupied squares, a1 = bit 0 .. h8 = bit 63
    16 bytes  the pieces on them from a1 up, 4 bits each, high half first:
              colour*6 + kind, White = 0, kinds pawn knight bishop rook queen king
    i16       score in centipawns from White's side, clamped to +-32000
    u8        result x 2 (2 = White won, 1 = draw, 0 = Black won)
    u8        side to move (0 = White, 1 = Black)
"""
import argparse, glob, gzip, multiprocessing, os

import numpy as np

RECORD = np.dtype([('occupied', '<u8'), ('pieces', 'u1', 16), ('score', '<i2'), ('result', 'u1'), ('stm', 'u1')])
BLOCK = 500_000  # positions handled at a time; only affects memory use

EMPTY = {ord(str(n)): '.' * n for n in range(1, 9)}
ONES = str.maketrans({'.': '0', **{c: '1' for c in 'PNBRQKpnbrqk'}})
CODES = str.maketrans({'.': None, **{c: f'{i:x}' for i, c in enumerate('PNBRQKpnbrqk')}})


def encode(line):
    """One datagen line as (occupied, pieces, score, result, stm)."""
    fen, score, result = line.rstrip('\n').split(' | ')
    board, side = fen.split(' ', 2)[:2]
    squares = ''.join(reversed(board.split('/'))).translate(EMPTY)  # a1 .. h8
    codes = squares.translate(CODES)
    if len(squares) != 64 or len(codes) > 32 or side not in 'wb':
        raise ValueError(line)
    occupied = int(squares.translate(ONES)[::-1], 2)
    score = max(-32000, min(32000, int(score)))
    return occupied, bytes.fromhex(codes.ljust(32, '0')), score, round(float(result) * 2), side == 'b'


def keys(records):
    """A 64-bit hash of board and side to move (the engine's split_mix steps)."""
    halves = records['pieces'].copy().view('<u8')
    # Spread the side to move over all 64 bits first: as a plain 0 or 1 it could
    # cancel out a piece on a1.
    h = records['stm'].astype(np.uint64) * ~np.uint64(0x9E3779B97F4A7C15)
    for part in (records['occupied'], halves[:, 0], halves[:, 1]):
        h = (h ^ part) + np.uint64(0x9E3779B97F4A7C15)
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
    return h


def split(job):
    """Step 1: one text file into its part of every shard."""
    path, prefix, number, outdir, shards = job
    outs = [open(f'{outdir}/{prefix}-{s:03}.part{number:03}', 'wb') for s in range(shards)]
    total = bad = 0

    def flush(rows):
        records = np.empty(len(rows), RECORD)
        records['occupied'] = [r[0] for r in rows]
        records['pieces'] = np.frombuffer(b''.join(r[1] for r in rows), np.uint8).reshape(-1, 16)
        for i, name in enumerate(('score', 'result', 'stm'), 2):
            records[name] = [r[i] for r in rows]
        shard = (keys(records) % np.uint64(shards)).astype(np.int64)
        order = np.argsort(shard, kind='stable')
        ends = np.cumsum(np.bincount(shard, minlength=shards))
        for s, block in enumerate(np.split(records[order], ends[:-1])):
            outs[s].write(block.tobytes())

    rows = []
    with (gzip.open if path.endswith('.gz') else open)(path, 'rt') as f:
        for line in f:
            try:
                rows.append(encode(line))
            except ValueError:
                bad += 1
                continue
            if len(rows) == BLOCK:
                flush(rows); total += len(rows); rows = []
    if rows:
        flush(rows); total += len(rows)
    for out in outs:
        out.close()
    print(f'{path}: {total} positions, {bad} bad lines', flush=True)
    return total


def finish(job):
    """Step 2: one shard's parts joined, without repeats, shuffled."""
    outdir, s, seed = job
    counts, held_back = [], None
    for prefix in ('val', 'train'):
        parts = sorted(glob.glob(f'{outdir}/{prefix}-{s:03}.part*'))
        records = np.concatenate([np.fromfile(p, RECORD) for p in parts] or [np.empty(0, RECORD)])
        k, first = np.unique(keys(records), return_index=True)
        if held_back is None:
            held_back = k
        else:
            first = first[~np.isin(k, held_back, assume_unique=True)]
        np.random.default_rng([seed, s]).shuffle(first)
        with open(f'{outdir}/{prefix}-{s:03}.tmp', 'wb') as f:
            f.write(records[first].tobytes())
        os.replace(f'{outdir}/{prefix}-{s:03}.tmp', f'{outdir}/{prefix}-{s:03}.bin')
        for p in parts:
            os.remove(p)
        counts.append(len(first))
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('outdir')
    p.add_argument('train', nargs='+')
    # Whole files, so no game is split between training and validation.
    p.add_argument('--validation', action='append', required=True)
    p.add_argument('--shards', type=int, default=64)
    p.add_argument('--workers', type=int, default=os.cpu_count())
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()
    assert not set(args.train) & set(args.validation), 'a file is in both sets'
    os.makedirs(args.outdir, exist_ok=True)
    assert not os.listdir(args.outdir), f'{args.outdir} is not empty'
    jobs = [(path, prefix, i, args.outdir, args.shards)
            for prefix, paths in (('val', args.validation), ('train', args.train))
            for i, path in enumerate(paths)]
    with multiprocessing.Pool(args.workers) as pool:
        total = sum(pool.imap_unordered(split, jobs))
    # Fewer at once: a shard must fit in memory, twice.
    with multiprocessing.Pool(min(args.workers, 4)) as pool:
        counts = pool.map(finish, [(args.outdir, s, args.seed) for s in range(args.shards)], 1)
    val, train = (sum(c) for c in zip(*counts))
    print(f'read {total}, kept {train} for training and {val} for validation, dropped {total - train - val} repeats')


if __name__ == '__main__':
    main()
