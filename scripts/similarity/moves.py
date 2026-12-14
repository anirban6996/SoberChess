#!/usr/bin/env python3
"""Similarity test: each engine's chosen move in every position (fixed time per move).
Every position starts fresh (ucinewgame), 1 thread, 16 MB hash.
usage: moves.py <positions.epd> <ms> <out.txt> <engine cmd> [name=value ...]
Writes one move per line, in the order of the positions; resumes if <out.txt>
already has lines."""
import os, sys
import chess, chess.engine

epd, ms, out, cmd = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
opts = dict(a.split("=", 1) for a in sys.argv[5:])
fens = [l.strip() for l in open(epd) if l.strip()]
done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
eng = chess.engine.SimpleEngine.popen_uci(cmd, cwd=os.path.dirname(os.path.abspath(cmd)))
cfg = {"Hash": 16}
if "Threads" in eng.options: cfg["Threads"] = 1
cfg.update(opts); eng.configure(cfg)
with open(out, "a") as f:
    for i, fen in enumerate(fens[done:], done):
        r = eng.play(chess.Board(fen), chess.engine.Limit(time=ms / 1000), game=i)
        f.write(r.move.uci() + "\n"); f.flush()
eng.quit()
