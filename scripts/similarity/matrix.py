#!/usr/bin/env python3
"""Similarity test: % of positions where two engines chose the same move.
usage: matrix.py <name>=<moves.txt> ..."""
import sys
runs = [a.split("=", 1) for a in sys.argv[1:]]
moves = {n: open(p).read().split() for n, p in runs}
n = min(len(m) for m in moves.values()); names = [r[0] for r in runs]
w = max(len(x) for x in names)
print(f"{n} positions\n" + " " * w + "".join(f"{x[:12]:>13}" for x in names))
for a in names:
    print(f"{a:{w}}" + "".join(f"{100*sum(x==y for x,y in zip(moves[a][:n],moves[b][:n]))/n:12.1f}%" if a!=b else f"{'':>13}" for b in names))
