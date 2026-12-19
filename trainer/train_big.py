"""Train a SoberChess NNUE on more data than fits in memory.

    python3 train_big.py shards/ --out sober.nnue [--hidden 512] [--buckets 8]
                    [--king-buckets 8] [--passes 10] [--checkpoint run.pt] ...

Same network, starting weights, target, loss and net file as train.py; what's
new is how it gets its data. It reads pack_data.py's shards one at a time, in a
new random order every pass, and unpacks positions on the GPU.

After every --save-every shards it writes a checkpoint. Run the same command
again and it carries on from there, with the same result as if it had never
stopped (bit for bit on the CPU). Delete the checkpoint to start over.
"""
import argparse, glob, os, time

import numpy as np
import torch

from pack_data import RECORD
from train import PAD, KingLayout, Net, fit_scale, integer_eval, quantise, to_bytes, to_fen


class Positions:
    """Packed records on the GPU, turned into network inputs a batch at a time."""

    def __init__(self, records, scale, result_weight, buckets, layout, device):
        g = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
        self.occupied = g(records['occupied'].view('<i8'))
        self.pieces = g(records['pieces'])
        self.stm = g(records['stm'])
        self.score = g(records['score'])
        self.result = g(records['result'])
        self.scale, self.result_weight, self.buckets, self.device = scale, result_weight, buckets, device
        self.pad = layout.pad
        self.table = torch.from_numpy(layout.table).to(device)

    def __len__(self):
        return len(self.stm)

    def codes(self, idx):
        """(row, slot, square, colour*6 + kind) of every piece, and the piece counts."""
        bits = (self.occupied[idx][:, None] >> torch.arange(64, device=self.device)) & 1
        row, square = bits.nonzero(as_tuple=True)
        slot = (bits.cumsum(1) - 1)[row, square]
        pair = self.pieces[idx][row, slot // 2].long()
        return row, slot, square, torch.where(slot % 2 == 0, pair >> 4, pair & 15), bits.sum(1)

    def batch(self, idx):
        row, slot, square, code, count = self.codes(idx)
        black_to_move = self.stm[idx].bool()
        colour, kind = code // 6, code % 6
        # As train.py's load: the engine numbers squares a8 = 0, the data a1 = 0.
        white = colour * 384 + kind * 64 + (square ^ 56)
        black = (1 - colour) * 384 + kind * 64 + square
        # Each side's king, in the engine's numbering from that side's view
        # (White: a8 = 0; Black: ranks mirrored, which is the data's own a1 = 0).
        kings = torch.zeros((len(idx), 2), dtype=torch.long, device=self.device)
        is_king = kind == 5
        kings[row[is_king], colour[is_king]] = square[is_king]
        white = self.table[kings[row, 0] ^ 56, white]
        black = self.table[kings[row, 1], black]
        ours = torch.full((len(idx), 32), self.pad, device=self.device)
        theirs = ours.clone()
        ours[row, slot] = torch.where(black_to_move[row], black, white)
        theirs[row, slot] = torch.where(black_to_move[row], white, black)
        bucket = ((count.clamp(min=1) - 1) * self.buckets // 32).clamp(max=self.buckets - 1)
        score, result = self.score[idx].double(), self.result[idx].double() / 2
        score = torch.where(black_to_move, -score, score)
        result = torch.where(black_to_move, 1 - result, result)
        target = self.result_weight * result + (1 - self.result_weight) * torch.sigmoid(score / self.scale)
        return ours, theirs, bucket, target.float()


def validation_error(net, positions):
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(positions), 65536):
            idx = torch.arange(i, min(i + 65536, len(positions)), device=positions.device)
            ours, theirs, bucket, target = positions.batch(idx)
            total += ((torch.sigmoid(net(ours, theirs, bucket)) - target) ** 2).sum().item()
    return total / len(positions)


def write_net(net, scale, positions, out, notes):
    """The integer net, sample evaluations to check the engine against, and notes."""
    q = quantise(net, scale)
    idx = torch.arange(min(10_000, len(positions)), device=positions.device)
    with torch.no_grad():
        ours, theirs, bucket, _ = positions.batch(idx)
        float_cp = net(ours, theirs, bucket).double().cpu().numpy() * scale
    int_cp = integer_eval(q, ours.cpu().numpy(), theirs.cpu().numpy(), bucket.cpu().numpy())
    rounding = float(np.abs(float_cp - int_cp).mean())
    row, slot, square, code, _ = positions.codes(idx[:200])
    pieces = torch.full((min(200, len(idx)), 32), PAD, device=positions.device)  # records' empty code
    pieces[row, slot] = code * 64 + square
    with open(out, 'wb') as f:
        f.write(to_bytes(q))
    with open(out + '.check', 'w') as f:
        for p, stm, cp in zip(pieces.cpu().numpy(), positions.stm[:200].cpu().numpy(), int_cp):
            f.write(f'{to_fen(p, bool(stm))} | {int(cp)}\n')
    with open(out + '.txt', 'w') as f:
        f.write(notes + f'scale: {scale:.1f}\nqa: {q["qa"]}, qb: {q["qb"]}\n'
                        f'mean quantisation difference: {rounding:.2f} cp\n')
    print(f'wrote {out}; mean difference from the float network {rounding:.2f} cp', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('shards')
    p.add_argument('--out', default='sober.nnue')
    p.add_argument('--checkpoint', default='run.pt')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--buckets', type=int, default=8)
    p.add_argument('--king-buckets', type=int, default=8)  # origin: setting — see train.py's KingLayout
    p.add_argument('--passes', type=int, default=10)       # origin: guess, to be measured
    p.add_argument('--batch', type=int, default=16384)
    p.add_argument('--lr', type=float, default=0.001)
    # The rate falls evenly on a log scale to this; the same as --lr = constant.
    p.add_argument('--lr-final', type=float, default=0.0001)  # origin: guess, to be measured
    p.add_argument('--result-weight', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--save-every', type=int, default=4, help='shards between checkpoints')
    p.add_argument('--validation-positions', type=int, default=4_000_000)
    p.add_argument('--stop-after', type=int, default=0, help='stop after this many shards (for testing)')
    args = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    files = sorted(glob.glob(f'{args.shards}/train-*.bin'))
    held = sorted(glob.glob(f'{args.shards}/val-*.bin'))
    assert files and held, f'no shards in {args.shards}'
    counts = [os.path.getsize(f) // RECORD.itemsize for f in files]
    print(f'device: {device}, {sum(counts)} training positions in {len(files)} shards', flush=True)

    # Everything that must not change when a run is resumed.
    fixed = {k: getattr(args, k) for k in ('hidden', 'buckets', 'king_buckets', 'passes', 'batch', 'lr', 'lr_final', 'result_weight',
                                           'seed', 'save_every', 'validation_positions')} | {'counts': counts}
    layout = KingLayout(args.king_buckets)
    net = Net(args.hidden, args.seed, args.buckets, layout).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    state = {'done': 0, 'step': 0, 'best': float('inf'), 'best_net': None, 'log': [], 'sum': 0.0, 'seen': 0}
    if os.path.exists(args.checkpoint):
        saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
        assert saved['fixed'] == fixed, f'{args.checkpoint} is from a run with other settings or data'
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        state, scale = saved['state'], saved['scale']
        print(f"resuming after {state['done']} of {args.passes * len(files)} shards", flush=True)
    else:
        sample = np.fromfile(files[0], RECORD, 5_000_000)
        scale = fit_scale(sample['score'].astype(np.float64), sample['result'].astype(np.float64) / 2)
    print(f'scale {scale:.1f} (fitted to our search scores)', flush=True)

    load = lambda r: Positions(r, scale, args.result_weight, args.buckets, layout, device)
    each = -(-args.validation_positions // len(held))
    validation = load(np.concatenate([np.fromfile(f, RECORD, each) for f in held]))
    steps = args.passes * sum(-(-c // args.batch) for c in counts)
    started, done_before = time.time(), state['done']

    while state['done'] < args.passes * len(files):
        turn, place = divmod(state['done'], len(files))
        shard = int(np.random.default_rng([args.seed, turn]).permutation(len(files))[place])
        data = load(np.fromfile(files[shard], RECORD))
        order = np.random.default_rng([args.seed, turn, shard]).permutation(len(data))
        order = torch.from_numpy(order).to(device)
        total = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, len(data), args.batch):
            for group in opt.param_groups:
                group['lr'] = args.lr * (args.lr_final / args.lr) ** (state['step'] / steps)
            idx = order[i:i + args.batch]
            ours, theirs, bucket, target = data.batch(idx)
            loss = ((torch.sigmoid(net(ours, theirs, bucket)) - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach().double() * len(idx)
            state['step'] += 1
        state['sum'] += total.item()
        state['seen'] += len(data)
        state['done'] += 1
        end = state['done'] == args.passes * len(files)
        if state['done'] % args.save_every == 0 or end:
            val = validation_error(net, validation)
            mark = ''
            if val < state['best']:
                state['best'], mark = val, '  (best)'
                state['best_net'] = {k: v.detach().clone() for k, v in net.state_dict().items()}
            line = (f"pass {state['done'] / len(files):.2f}: training error {state['sum'] / state['seen']:.6f}, "
                    f'validation error {val:.6f}{mark}')
            state['sum'], state['seen'] = 0.0, 0
            state['log'].append(line)
            rate = (time.time() - started) / (state['done'] - done_before)
            print(f"{line} ({rate:.0f} s a shard)", flush=True)
            torch.save({'fixed': fixed, 'net': net.state_dict(), 'opt': opt.state_dict(), 'state': state, 'scale': scale},
                       args.checkpoint + '.tmp')
            os.replace(args.checkpoint + '.tmp', args.checkpoint)
        if args.stop_after and state['done'] - done_before >= args.stop_after:
            return

    net.load_state_dict(state['best_net'])
    settings = ''.join(f'{k.replace("_", " ")}: {v}\n' for k, v in fixed.items() if k != 'counts')
    write_net(net, scale, validation, args.out,
              'SoberChess NNUE, trained from random weights by trainer/train_big.py.\n'
              f'data: {sum(counts)} training positions in {len(files)} shards\n{settings}'
              f"best validation error: {state['best']:.6f}\ndevice: {device}\n\n" + '\n'.join(state['log']) + '\n')


if __name__ == '__main__':
    main()
