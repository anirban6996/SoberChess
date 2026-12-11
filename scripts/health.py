#!/usr/bin/env python3
"""Find crashes, time losses, illegal moves and blunders in played games.

Reads PGN files written by fastchess (scripts/elo.sh, scripts/sprt.sh) and
reports two things:

1. Problems: every game that ended any way except a normal finish or an
   adjudication (time forfeit, illegal move, crash or disconnect, stall),
   plus warning lines from the fastchess.log next to each PGN.
2. Blunders: Stockfish evaluates every position of the chosen games once.
   A SoberChess move is a blunder when it drops the mover's evaluation by at
   least --drop centipawns (best before, minus what the move left), unless
   the position was already decided (|eval| >= --decided before the move).

    scripts/health.py                          newest 20 games of every run
    scripts/health.py --games 100 --nodes 500000
    scripts/health.py .elo/runs/<run>/sf2100.pgn
    scripts/health.py --problems-only          no Stockfish, all games

Moves come as SAN in the PGNs; each one is matched to SoberChess's own
legal-move list (`go perft 1`), so the script needs no chess library.
Blunders are written, with their positions, to .elo/health/<time>.txt.
"""

import argparse
import concurrent.futures
import datetime
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "target", "release", "sober-chess")
DEFAULT_SF = os.path.expanduser("~/Dev/stockfish/stockfish-linux-x86-64-universal")

# A drop this large, in centipawns, counts as a blunder. Two pawns: a lost
# piece minus a pawn of compensation, well above evaluation noise.
# origin: guess. A setting, not part of the engine.
DEFAULT_DROP = 200
# Positions already this far from equal (either way) are "decided": losing
# more there is rarely what lost the game.
# origin: guess.
DEFAULT_DECIDED = 1000
# Stockfish's work per position. Enough to see 2-3 move tactics.
# origin: guess.
DEFAULT_NODES = 300_000
MATE_CP = 10_000

NORMAL_ENDINGS = {"normal", "adjudication"}
LOG_WARNINGS = re.compile(
    r"illegal|disconnect|crash|stall|time forfeit|loses on time|timeout|panic|error",
    re.IGNORECASE,
)


def read_pgn_games(path):
    """Yields (tags, movetext) for each game in a PGN file."""
    tags, moves = {}, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            m = re.match(r'^\[(\w+) "(.*)"\]$', line)
            if m:
                if moves:
                    yield tags, " ".join(moves)
                    tags, moves = {}, []
                tags[m.group(1)] = m.group(2)
            elif line:
                moves.append(line)
    if tags:
        yield tags, " ".join(moves)


def san_moves(movetext):
    """[(san, is_book)] from a movetext with {comments} after moves."""
    out = []
    tokens = re.findall(r"\{[^}]*\}|[^\s{}]+", movetext)
    for tok in tokens:
        if tok.startswith("{"):
            if out and "book" in tok:
                out[-1] = (out[-1][0], True)
            continue
        if re.match(r"^\d+\.+$", tok) or tok in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        tok = re.sub(r"^\d+\.+", "", tok)
        if tok:
            out.append((tok, False))
    return out


class Engine:
    """A SoberChess process used only to list legal moves and print FENs."""

    def __init__(self):
        self.p = subprocess.Popen(
            [ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def ask(self, command, until):
        self.p.stdin.write(command + "\n")
        self.p.stdin.flush()
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("SoberChess exited")
            lines.append(line.rstrip("\n"))
            if line.startswith(until):
                return lines

    def position(self, start_fen, uci_moves):
        base = f"fen {start_fen}" if start_fen else "startpos"
        cmd = f"position {base}" + (" moves " + " ".join(uci_moves) if uci_moves else "")
        fen = [l for l in self.ask(cmd + "\nd", "Hash:") if l.startswith("Fen: ")][0][5:]
        legal = [
            l.split(":")[0]
            for l in self.ask("go perft 1", "Nodes searched")
            if re.match(r"^[a-h][1-8][a-h][1-8][qrbn]?: \d+$", l)
        ]
        return fen, legal

    def close(self):
        self.p.stdin.write("quit\n")
        self.p.stdin.flush()
        self.p.wait()


def piece_at(fen, square):
    """The FEN letter on a square like 'e4', or None."""
    rows = fen.split()[0].split("/")
    file, rank = ord(square[0]) - ord("a"), int(square[1])
    col = 0
    for ch in rows[8 - rank]:
        if ch.isdigit():
            col += int(ch)
        else:
            if col == file:
                return ch
            col += 1
    return None


def san_to_uci(san, fen, legal):
    """Matches a SAN move to one of the legal UCI moves."""
    san = san.rstrip("+#!?")
    white = fen.split()[1] == "w"
    if san.startswith("O-O"):
        rank = "1" if white else "8"
        target = "e%sc%s" % (rank, rank) if san.startswith("O-O-O") else "e%sg%s" % (rank, rank)
        return target if target in legal else None
    promo = ""
    m = re.search(r"=?([QRBN])$", san)
    if m and re.search(r"[a-h][18]=?[QRBN]$", san):
        promo = m.group(1).lower()
        san = san[: m.start()]
    piece = san[0] if san[0] in "KQRBN" else "P"
    body = san[1:] if piece != "P" else san
    body = body.replace("x", "")
    dest, hint = body[-2:], body[:-2]
    want = piece if white else piece.lower()
    found = [
        mv
        for mv in legal
        if mv[2:4] == dest
        and mv[4:] == promo
        and piece_at(fen, mv[:2]) == want
        and all(c in mv[:2] for c in hint)
    ]
    return found[0] if len(found) == 1 else None


def stockfish_evals(sf, positions, nodes):
    """Stockfish's score (cp, side to move) for each (start_fen, moves) position."""
    p = subprocess.Popen([sf], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(cmd):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    send("uci")
    send("setoption name Threads value 1")
    send("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    out = []
    for start_fen, moves in positions:
        base = f"fen {start_fen}" if start_fen else "startpos"
        send(f"position {base}" + (" moves " + " ".join(moves) if moves else ""))
        send(f"go nodes {nodes}")
        score, best = 0, None
        while True:
            line = p.stdout.readline()
            if line.startswith("info") and " score " in line:
                m = re.search(r" score (cp|mate) (-?\d+)", line)
                if m.group(1) == "cp":
                    score = int(m.group(2))
                else:
                    n = int(m.group(2))
                    score = MATE_CP - abs(n) if n > 0 else -MATE_CP + abs(n)
                    if n == 0:
                        score = -MATE_CP
            if line.startswith("bestmove"):
                best = line.split()[1]
                break
        out.append((score, best))
    send("quit")
    p.wait()
    return out


def is_ours(name, pattern):
    return re.search(pattern, name) is not None


def analyse_game(args, path, tags, movetext):
    """Returns (blunders, error) for one game."""
    engine = Engine()
    try:
        start_fen = tags.get("FEN")
        moves = san_moves(movetext)
        fens, uci, books = [], [], []
        for san, book in moves:
            fen, legal = engine.position(start_fen, uci)
            mv = san_to_uci(san, fen, legal)
            if mv is None:
                return [], f"{os.path.basename(path)} round {tags.get('Round')}: can't read move {san} in {fen}"
            fens.append(fen)
            uci.append(mv)
            books.append(book)
        positions = [(start_fen, uci[:i]) for i in range(len(uci) + 1)]
        evals = stockfish_evals(args.sf, positions, args.nodes)
    finally:
        engine.close()

    blunders = []
    white, black = tags.get("White", "?"), tags.get("Black", "?")
    first_white = (start_fen or "w").split()[1 if start_fen else 0] != "b"
    for i, mv in enumerate(uci):
        mover_white = (i % 2 == 0) == first_white
        mover = white if mover_white else black
        if books[i] or not is_ours(mover, args.player):
            continue
        before, best = evals[i]
        after = -evals[i + 1][0]
        drop = before - after
        if drop >= args.drop and abs(before) < args.decided:
            blunders.append(
                {
                    "file": path,
                    "round": tags.get("Round", "?"),
                    "mover": mover,
                    "ply": i + 1,
                    "fen": fens[i],
                    "played": mv,
                    "best": best,
                    "before": before,
                    "after": after,
                    "result": tags.get("Result", "?"),
                }
            )
    return blunders, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn", nargs="*", help="PGN files (default: every run in .elo/)")
    ap.add_argument("--games", type=int, default=20, help="newest games per file to check for blunders")
    ap.add_argument("--nodes", type=int, default=DEFAULT_NODES)
    ap.add_argument("--drop", type=int, default=DEFAULT_DROP)
    ap.add_argument("--decided", type=int, default=DEFAULT_DECIDED)
    ap.add_argument("--player", default=r"^(SoberChess|new-|base-)", help="regex for our engine's PGN name")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--sf", default=os.environ.get("SF", DEFAULT_SF))
    ap.add_argument("--problems-only", action="store_true")
    args = ap.parse_args()

    files = args.pgn or sorted(
        glob.glob(os.path.join(ROOT, ".elo", "runs", "*", "*.pgn"))
        + glob.glob(os.path.join(ROOT, ".elo", "sprt", "*", "games.pgn"))
    )
    if not files:
        sys.exit("no PGN files found")

    # 1. Problems: abnormal endings and log warnings.
    problems, total = [], 0
    chosen = []
    for path in files:
        games = list(read_pgn_games(path))
        total += len(games)
        for tags, movetext in games:
            ending = tags.get("Termination", "normal")
            if ending not in NORMAL_ENDINGS:
                problems.append(f"{path} round {tags.get('Round')}: {ending} ({tags.get('White')} vs {tags.get('Black')}, {tags.get('Result')})")
        chosen += [(path, t, m) for t, m in games[-args.games:]]
        log = os.path.join(os.path.dirname(path), "fastchess.log")
        if os.path.exists(log):
            with open(log, errors="replace") as f:
                for line in f:
                    if LOG_WARNINGS.search(line) and not line.startswith(("Started game", "Finished game")):
                        problems.append(f"{log}: {line.strip()}")
    print(f"Games read: {total} in {len(files)} files")
    print(f"Problems (crash, illegal move, time loss, stall, log warning): {len(problems)}")
    for p in problems[:50]:
        print("  " + p)
    if len(problems) > 50:
        print(f"  ... and {len(problems) - 50} more")
    if args.problems_only:
        sys.exit(1 if problems else 0)

    # 2. Blunders.
    if not os.access(args.sf, os.X_OK):
        sys.exit(f"Stockfish not found at {args.sf} (set SF=... or --sf)")
    if not os.access(ENGINE, os.X_OK):
        sys.exit("build first: cargo build --release")
    print(f"\nChecking {len(chosen)} games for blunders (Stockfish {args.nodes} nodes/position, drop >= {args.drop} cp)...")
    blunders, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for found, err in pool.map(lambda g: analyse_game(args, *g), chosen):
            blunders += found
            if err:
                errors.append(err)
    ours = sum(1 for _ in chosen)
    print(f"Blunders: {len(blunders)} in {ours} games")
    for e in errors:
        print("  could not read: " + e)

    os.makedirs(os.path.join(ROOT, ".elo", "health"), exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    report = os.path.join(ROOT, ".elo", "health", f"{stamp}.txt")
    with open(report, "w") as f:
        for b in sorted(blunders, key=lambda b: -(b["before"] - b["after"])):
            line = (
                f"{b['before'] - b['after']:5d} cp  {b['mover']} played {b['played']} (Stockfish: {b['best']}), "
                f"{b['before']:+d} -> {b['after']:+d}, ply {b['ply']}, game result {b['result']}\n"
                f"       fen {b['fen']}\n"
                f"       {os.path.relpath(b['file'], ROOT)} round {b['round']}\n"
            )
            f.write(line)
    for b in sorted(blunders, key=lambda b: -(b["before"] - b["after"]))[:15]:
        print(f"  {b['before'] - b['after']:5d} cp  {b['played']} (best {b['best']})  {b['fen']}")
    print(f"\nFull list: {os.path.relpath(report, ROOT)}")


if __name__ == "__main__":
    main()
