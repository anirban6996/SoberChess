#!/usr/bin/env python3
"""Check SoberChess's move generator against Stockfish, move by move.

For each position, both engines run `go perft N`: for every legal move, how
many move sequences of length N start with it. Any difference means one
engine allows a move the other doesn't, somewhere in the tree, which is how
rule bugs (en passant, castling, promotion, pins, check) show up.

    scripts/perft_vs_stockfish.py                 tricky positions + 300 random ones
    scripts/perft_vs_stockfish.py --random 2000   more random positions
    SF=/path/to/stockfish scripts/perft_vs_stockfish.py

Random positions come from random games from the start and from the tricky
positions, so they cover openings, middlegames and endgames. On a mismatch it
follows the differing move down the tree until it finds the exact position
and move the engines disagree on, then prints it.
"""

import argparse
import glob
import os
import random
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Positions chosen to hit rule edge cases; depth keeps each under a few seconds.
TRICKY = [
    ("start position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4),
    ("kiwipete: castling, pins, en passant", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3),
    ("en passant along a rank would expose the king", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5),
    ("promotions and castling with a checking pawn", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4),
    ("position 5: promotion with capture", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3),
    ("en passant is illegal: pinned by a rook on the rank", "3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 5),
    ("en passant is illegal: pinned by a bishop", "8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 5),
    ("en passant capture gives check", "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 5),
    ("en passant to escape check", "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1", 5),
    ("en passant is the only legal move", "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1", 5),
    ("short castling gives check", "5k2/8/8/8/8/8/8/4K2R w K - 0 1", 5),
    ("long castling gives check", "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 5),
    ("castling rights and bishops on long diagonals", "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 3),
    ("castling through or out of check", "r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 3),
    ("castling: rook attacked is still allowed", "r3k2r/8/8/8/8/8/8/R3K1qR w KQkq - 0 1", 3),
    ("castling: b1/b8 attacked is still allowed", "r3k2r/8/8/8/8/8/8/1q2K2R w Kkq - 0 1", 3),
    ("promote out of check", "2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 5),
    ("discovered check", "8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 4),
    ("promote to give check", "4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 5),
    ("underpromotion to avoid stalemate", "8/P1k5/K7/8/8/8/8/8 w - - 0 1", 5),
    ("self stalemate", "K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6),
    ("stalemate and checkmate", "8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 6),
    ("double check", "8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4),
    ("checkmated: no moves", "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", 1),
    ("stalemated: no moves", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 1),
]


class Engine:
    def __init__(self, cmd):
        self.p = subprocess.Popen([cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci")
        self.wait("uciok")

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def wait(self, prefix):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            line = line.strip()
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def perft(self, fen, moves, depth):
        """{move: count} for the position after `moves`."""
        self.send(f"position fen {fen}" + (" moves " + " ".join(moves) if moves else ""))
        self.send(f"go perft {depth}")
        out = {}
        for line in self.wait("Nodes searched"):
            head, _, count = line.partition(": ")
            if count.isdigit() and 4 <= len(head) <= 5 and head[0] in "abcdefgh":
                out[head] = int(count)
        return out

    def close(self):
        self.send("quit")
        self.p.wait(timeout=10)


def find_bug(sober, sf, fen, moves, depth):
    """Follow differing moves down until the exact disagreement is found."""
    while True:
        a, b = sober.perft(fen, moves, depth), sf.perft(fen, moves, depth)
        extra, missing = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        if extra or missing or depth == 1:
            return moves, extra, missing
        diff = next(m for m in sorted(a) if a[m] != b[m])
        moves, depth = moves + [diff], depth - 1


def random_positions(sf, count, rng):
    """(fen, moves) pairs reached by random play, using Stockfish's move list."""
    starts = [fen for _, fen, _ in TRICKY]
    out = []
    while len(out) < count:
        fen, moves = rng.choice(starts), []
        for _ in range(rng.randint(4, 80)):
            legal = list(sf.perft(fen, moves, 1))
            if not legal:
                break
            moves.append(rng.choice(legal))
        out.append((fen, moves))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=300, help="random positions to check")
    ap.add_argument("--depth", type=int, default=3, help="perft depth for random positions")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    sf_path = os.environ.get("SF") or shutil.which("stockfish") or next(
        iter(sorted(glob.glob(os.path.expanduser("~/Dev/stockfish/stockfish*")))), None)
    if not sf_path:
        sys.exit("Stockfish not found; set SF=/path/to/stockfish")
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=ROOT, check=True)
    sober = Engine(os.path.join(ROOT, "target", "release", "sober-chess"))
    sf = Engine(sf_path)

    failures = 0

    def check(label, fen, moves, depth):
        nonlocal failures
        a, b = sober.perft(fen, moves, depth), sf.perft(fen, moves, depth)
        if a == b:
            return sum(a.values())
        failures += 1
        path, extra, missing = find_bug(sober, sf, fen, moves, depth)
        print(f"\nMISMATCH: {label}\n  position fen {fen}" + (" moves " + " ".join(path) if path else ""))
        if extra:
            print(f"  SoberChess allows, Stockfish doesn't: {' '.join(extra)}")
        if missing:
            print(f"  Stockfish allows, SoberChess doesn't: {' '.join(missing)}")
        return None

    print("Tricky positions:")
    for label, fen, depth in TRICKY:
        n = check(label, fen, [], depth)
        print(f"  {'ok  ' if n is not None else 'FAIL'} {label} (depth {depth}{f', {n:,} leaves' if n is not None else ''})")

    print(f"\nRandom positions: {a.random} at depth {a.depth}")
    rng = random.Random(a.seed)
    leaves = 0
    for i, (fen, moves) in enumerate(random_positions(sf, a.random, rng), 1):
        n = check(f"random position {i}", fen, moves, a.depth)
        leaves += n or 0
    print(f"  checked {leaves:,} leaf positions")

    sober.close()
    sf.close()
    print("\nAll positions agree with Stockfish." if failures == 0 else f"\n{failures} mismatches.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
