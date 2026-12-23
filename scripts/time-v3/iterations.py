"""iterations.py ENGINE NET POSITIONS OUT [workers]: each position searched with
iterative deepening for up to 6 s (`go movetime`, no prediction), and every
finished iteration's depth, time and nodes written as one JSON line."""
import json, subprocess, sys
from multiprocessing import Pool
engine, net, positions, out = sys.argv[1:5]
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 16

def search(fen):
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.stdin.write(f'uci\nsetoption name EvalFile value {net}\nsetoption name Hash value 16\n'
                  f'ucinewgame\nposition fen {fen}\ngo movetime 6000\n'); p.stdin.flush()
    its = []
    for line in p.stdout:
        w = line.split()
        if w[:1] == ['info'] and 'depth' in w and 'nodes' in w and 'time' in w and 'pv' in w:
            v = lambda k: int(w[w.index(k) + 1])
            its.append((v('depth'), v('time'), v('nodes')))
        if line.startswith('bestmove'):
            break
    p.stdin.write('quit\n'); p.stdin.flush(); p.wait()
    # Keep the last report per depth (aspiration re-searches report again).
    last = {}
    for d, t, n in its:
        last[d] = (d, t, n)
    return {'fen': fen, 'iterations': [last[d] for d in sorted(last)]}

if __name__ == '__main__':
    fens = [l.split(' | ')[0] for l in open(positions)]
    with Pool(workers) as pool, open(out, 'w') as f:
        for i, r in enumerate(pool.imap_unordered(search, fens, chunksize=4)):
            f.write(json.dumps(r) + '\n')
            if i % 200 == 0:
                print(i, flush=True)
