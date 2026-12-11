#!/usr/bin/env python3
"""Run SoberChess on a file of test positions and check its moves.

Each line: `name | FEN | bm <move> [<move> ...] | note` (UCI moves; any
listed move passes). Lines starting with # are comments.

    scripts/positions.py tests/positions/anti_engine.txt
    scripts/positions.py FILE --movetime 3000
    scripts/positions.py FILE --option EvalFile=data/nnue-local-2.bin

Exits with 1 if any position fails, so it can run in scripts and CI.
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "target", "release", "sober-chess")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--movetime", type=int, default=1000, help="ms per position")
    ap.add_argument("--option", action="append", default=[], help="UCI option NAME=VALUE")
    ap.add_argument("--engine", default=ENGINE)
    args = ap.parse_args()

    p = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(cmd):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    for opt in args.option:
        name, value = opt.split("=", 1)
        send(f"setoption name {name} value {value}")
    passed = failed = 0
    with open(args.file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, fen, expect, note = [x.strip() for x in line.split("|")]
            kind, *moves = expect.split()
            assert kind == "bm", f"{name}: only 'bm' is supported"
            send("ucinewgame")
            send(f"position fen {fen}")
            send(f"go movetime {args.movetime}")
            score = ""
            while True:
                out = p.stdout.readline()
                if not out:
                    sys.exit("engine exited (crash?) on " + name)
                if " score " in out:
                    parts = out.split()
                    i = parts.index("score")
                    score = f"{parts[i + 1]} {parts[i + 2]}"
                if out.startswith("bestmove"):
                    played = out.split()[1]
                    break
            ok = played in moves
            passed += ok
            failed += not ok
            mark = "ok  " if ok else "FAIL"
            want = "" if ok else f" (wanted {' or '.join(moves)})"
            print(f"{mark} {name:22s} played {played:6s} score {score:12s}{want}  -- {note}")
    send("quit")
    p.wait()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
