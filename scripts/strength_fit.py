#!/usr/bin/env python3
"""Rate every player in .elo/strength/*.pgn at once.

Players named SF<elo> are pinned to that rating; every L<n> (SoberChess at
Skill Level n) is fitted. It's the same Elo model as elo_report.py, extended to
many players: maximise the likelihood of all the results, one rating at a time,
until nothing moves.
"""

import glob
import math
import os
import re
import sys
from collections import defaultdict


def games(directory):
    """[(white, black, white's points)] from every PGN in the directory."""
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "*.pgn"))):
        tags = {}
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r'\[(White|Black|Result) "(.*)"\]', line)
                if not m:
                    continue
                tags[m.group(1)] = m.group(2)
                if m.group(1) == "Result":
                    pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(m.group(2))
                    if pts is not None and "White" in tags and "Black" in tags:
                        out.append((tags["White"], tags["Black"], pts))
                    tags = {}
    return out


def expected(r, opp):
    return 1 / (1 + 10 ** ((opp - r) / 400))


def fit(results):
    # score[a][b] = [points a took from b, games]
    score = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for w, b, pts in results:
        score[w][b][0] += pts
        score[w][b][1] += 1
        score[b][w][0] += 1 - pts
        score[b][w][1] += 1
    players = sorted(score)
    rating = {p: float(p[2:]) if p.startswith("SF") else 1500.0 for p in players}
    free = [p for p in players if not p.startswith("SF")]

    def loglik(p, r):
        s = 0.0
        for opp, (pts, n) in score[p].items():
            e = min(max(expected(r, rating[opp]), 1e-9), 1 - 1e-9)
            s += pts * math.log(e) + (n - pts) * math.log(1 - e)
        return s

    for _ in range(100):
        moved = 0.0
        for p in free:
            lo, hi = -1000.0, 4000.0
            for _ in range(100):  # golden-section search, as in elo_report.py
                a, b = hi - (hi - lo) / 1.618, lo + (hi - lo) / 1.618
                if loglik(p, a) < loglik(p, b):
                    lo = a
                else:
                    hi = b
            new = (lo + hi) / 2
            moved = max(moved, abs(new - rating[p]))
            rating[p] = new
        if moved < 0.5:
            break

    k = math.log(10) / 400
    rows = []
    for p in players:
        n = sum(g for _, g in score[p].values())
        pts = sum(s for s, _ in score[p].values())
        info = sum(g * expected(rating[p], rating[o]) * (1 - expected(rating[p], rating[o])) * k * k
                   for o, (_, g) in score[p].items())
        err = None if p.startswith("SF") or info == 0 else 1.96 / math.sqrt(info)
        rows.append((p, rating[p], err, n, pts))
    return rows


def main():
    directory = sys.argv[1]
    rows = fit(games(directory))
    if not rows:
        sys.exit(f"no games in {directory}")
    print(f"\n{'player':>8} {'rating':>7} {'±95%':>6} {'games':>6} {'score':>6}")
    for p, r, err, n, pts in sorted(rows, key=lambda x: x[1]):
        e = "pinned" if err is None else f"{err:.0f}"
        print(f"{p:>8} {r:7.0f} {e:>6} {n:6d} {100 * pts / n:5.1f}%")

    levels = sorted((int(p[1:]), r) for p, r, *_ in rows if p.startswith("L"))
    print("\nPaste into src/strength.rs (level 20 is full strength, from docs/ELO.md):")
    print(f"const ELO_BY_LEVEL: [(f64, f64); {len(levels) + 1}] = [")
    for lv, r in levels:
        print(f"    ({lv}.0, {round(r, -1):.1f}),")
    print("    (20.0, <full strength>),\n];")


if __name__ == "__main__":
    main()
