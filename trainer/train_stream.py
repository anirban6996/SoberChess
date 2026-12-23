"""Train a SoberChess NNUE straight from `sober-chess datagen` text files.

    python3 train_stream.py --validation val.txt.gz train1.txt.gz ... --out sober.nnue
                    [--hidden 512] [--king-buckets 8] [--passes 2] [--checkpoint run.pt]

train_big.py without the packing step, for a machine whose disk can't hold the
packed shards: each text file is one shard here. While the net trains on one
file, worker processes read and encode the next (pack_data.py's `encode`).
Within each file, repeats are dropped (only what the network sees counts as
the position) and so are positions that occur in the validation file; then
the file is shuffled. Repeats across files stay.

Files come in a new random order every pass. Checkpoints, resuming and the net
file are as in train_big.py.
"""
import argparse, gzip, os, threading, time
from multiprocessing import Pool

import numpy as np
import torch

from pack_data import RECORD, encode, keys
from train import KingLayout, Net, fit_scale
from train_big import Positions, validation_error, write_net

LINES = 200_000  # lines per worker task; only affects memory use


def encode_block(lines):
    records = np.empty(len(lines), RECORD)
    rows = []
    for line in lines:
        try:
            rows.append(encode(line))
        except ValueError:
            pass
    records = records[:len(rows)]
    records['occupied'] = [r[0] for r in rows]
    records['pieces'] = np.frombuffer(b''.join(r[1] for r in rows), np.uint8).reshape(-1, 16)
    for i, name in enumerate(('score', 'result', 'stm'), 2):
        records[name] = [r[i] for r in rows]
    return records


def blocks(path, limit=None):
    with (gzip.open if path.endswith('.gz') else open)(path, 'rt') as f:
        block, n = [], 0
        for line in f:
            block.append(line)
            n += 1
            if len(block) == LINES:
                yield block
                block = []
            if limit and n >= limit:
                break
        if block:
            yield block


def read(path, pool, held_back=None, limit=None, seed=None):
    """One file as unique records (without the validation positions), shuffled."""
    records = np.concatenate(list(pool.imap(encode_block, blocks(path, limit))))
    k, first = np.unique(keys(records), return_index=True)
    if held_back is not None:
        first = first[~np.isin(k, held_back, assume_unique=True)]
    np.random.default_rng(seed).shuffle(first)
    return records[first]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('train', nargs='+')
    p.add_argument('--validation', required=True)
    p.add_argument('--validation-positions', type=int, default=1_000_000)
    p.add_argument('--out', default='sober.nnue')
    p.add_argument('--checkpoint', default='run.pt')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--buckets', type=int, default=8)
    p.add_argument('--king-buckets', type=int, default=8)
    p.add_argument('--passes', type=int, default=2)
    p.add_argument('--batch', type=int, default=16384)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--lr-final', type=float, default=0.0001)
    p.add_argument('--result-weight', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--workers', type=int, default=4, help='processes reading the next file')
    p.add_argument('--stop-after', type=int, default=0, help='stop after this many files (for testing)')
    args = p.parse_args()
    assert args.validation not in args.train, 'the validation file is also a training file'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    files = sorted(args.train)
    sizes = [os.path.getsize(f) for f in files]
    fixed = {k: getattr(args, k) for k in ('hidden', 'buckets', 'king_buckets', 'passes', 'batch', 'lr', 'lr_final',
                                           'result_weight', 'seed', 'validation_positions')} | {'files': [os.path.basename(f) for f in files], 'sizes': sizes}
    pool = Pool(args.workers)
    layout = KingLayout(args.king_buckets)
    net = Net(args.hidden, args.seed, args.buckets, layout).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    state = {'done': 0, 'step': 0, 'best': float('inf'), 'best_net': None, 'log': [], 'positions': 0}
    held = read(args.validation, pool, limit=args.validation_positions, seed=[args.seed, 9999])
    held_keys = np.unique(keys(held))
    if os.path.exists(args.checkpoint):
        saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
        assert saved['fixed'] == fixed, f'{args.checkpoint} is from a run with other settings or data'
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        state, scale = saved['state'], saved['scale']
        print(f"resuming after {state['done']} of {args.passes * len(files)} files", flush=True)
    else:
        scale = fit_scale(held['score'].astype(np.float64), held['result'].astype(np.float64) / 2)
    print(f'device: {device}, {len(files)} files, {torch.get_num_threads()} threads; scale {scale:.1f}', flush=True)
    validation = Positions(held, scale, args.result_weight, args.buckets, layout, device)
    # Steps for the learning-rate schedule: from the file sizes (positions per
    # byte measured on the first file read), so it's known before reading them all.
    order_of = lambda turn: np.random.default_rng([args.seed, turn]).permutation(len(files))
    file_at = lambda done: files[order_of(done // len(files))[done % len(files)]]
    total = args.passes * len(files)
    nxt = {}

    def prefetch(done):
        if done < total:
            nxt[done] = read(file_at(done), pool, held_keys, seed=[args.seed, done])

    prefetch(state['done'])
    started, done_before = time.time(), state['done']
    steps = None
    while state['done'] < total:
        records = nxt.pop(state['done'])
        loader = threading.Thread(target=prefetch, args=(state['done'] + 1,))
        loader.start()
        if steps is None:
            per_byte = len(records) / os.path.getsize(file_at(state['done']))
            steps = args.passes * sum(-(-int(s * per_byte) // args.batch) for s in sizes)
            state.setdefault('steps', steps)
            steps = state['steps']
        data = Positions(records, scale, args.result_weight, args.buckets, layout, device)
        total_loss = torch.zeros((), dtype=torch.float64, device=device)
        t0 = time.time()
        for i in range(0, len(data), args.batch):
            for group in opt.param_groups:
                group['lr'] = args.lr * (args.lr_final / args.lr) ** min(state['step'] / steps, 1.0)
            idx = torch.arange(i, min(i + args.batch, len(data)), device=device)
            ours, theirs, bucket, target = data.batch(idx)
            loss = ((torch.sigmoid(net(ours, theirs, bucket)) - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.detach().double() * len(idx)
            state['step'] += 1
        state['done'] += 1
        state['positions'] += len(data)
        val = validation_error(net, validation)
        mark = ''
        if val < state['best']:
            state['best'], mark = val, '  (best)'
            state['best_net'] = {k: v.detach().clone() for k, v in net.state_dict().items()}
        line = (f"pass {state['done'] / len(files):.2f}: training error {total_loss.item() / len(data):.6f}, "
                f"validation error {val:.6f}{mark}")
        state['log'].append(line)
        rate = len(data) / (time.time() - t0)
        print(f'{line} ({len(data)} positions, {rate:.0f} a second)', flush=True)
        loader.join()
        torch.save({'fixed': fixed, 'net': net.state_dict(), 'opt': opt.state_dict(), 'state': state, 'scale': scale},
                   args.checkpoint + '.tmp')
        os.replace(args.checkpoint + '.tmp', args.checkpoint)
        if args.stop_after and state['done'] - done_before >= args.stop_after:
            return

    net.load_state_dict(state['best_net'])
    settings = ''.join(f'{k.replace("_", " ")}: {v}\n' for k, v in fixed.items() if k not in ('files', 'sizes'))
    write_net(net, scale, validation, args.out,
              'SoberChess NNUE, trained from random weights by trainer/train_stream.py.\n'
              f"data: {len(files)} files, {state['positions']} positions seen\n{settings}"
              f"best validation error: {state['best']:.6f}\ndevice: {device}\n\n" + '\n'.join(state['log']) + '\n')


if __name__ == '__main__':
    main()
