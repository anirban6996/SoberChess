#!/usr/bin/env python3
"""Positions for the similarity test (docs/SIMILARITY.md).

Source: Lichess open database, January 2013 (CC0), human games, so no engine's
own play chose them. One position per game, at a random ply 20-100 (seed 1),
not in check, at least 10 legal moves, no repeats. Then a filter keeps only
positions with more than one reasonable move, judged by Stockfish 19 at full
strength (multipv 2, depth 12): best score within +-200 cp and the second-best
move within 50 cp of the best. Otherwise every engine finds the same forced
move and the test measures nothing.
usage: positions.py <pgn.zst> <stockfish> <how many> <out.epd>"""
import random, subprocess, sys
import chess, chess.engine, chess.pgn

pgn_zst, sf_path, want, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rng = random.Random(1)
zst = subprocess.Popen(["zstdcat", pgn_zst], stdout=subprocess.PIPE, text=True)
sf = chess.engine.SimpleEngine.popen_uci(sf_path)
sf.configure({"Threads": 1, "Hash": 16})
seen, kept, tried = set(), [], 0
with open(out, "w") as f:
    while len(kept) < want:
        game = chess.pgn.read_game(zst.stdout)
        if game is None: break
        moves = list(game.mainline_moves())
        if len(moves) < 21: continue
        ply = rng.randint(20, min(100, len(moves) - 1))
        board = game.board()
        for m in moves[:ply]: board.push(m)
        key = " ".join(board.fen().split()[:4])
        if board.is_check() or board.legal_moves.count() < 10 or key in seen: continue
        seen.add(key); tried += 1
        infos = sf.analyse(board, chess.engine.Limit(depth=12), multipv=2)
        if len(infos) < 2: continue
        a, b = (i["score"].pov(board.turn) for i in infos)
        if a.is_mate() or b.is_mate(): continue
        a, b = a.score(), b.score()
        if abs(a) <= 200 and a - b <= 50:
            kept.append(board.fen()); f.write(board.fen() + "\n"); f.flush()
sf.quit(); zst.kill()
print(f"kept {len(kept)} of {tried} candidate positions")
