#!/usr/bin/env python3
"""Rating reports for scripts/elo.sh.

    elo_report.py fit <run-dir>          print the fit for one run, write <run-dir>/summary.json
    elo_report.py history <docs-dir>     rebuild docs/ELO.md from docs/elo/*.json

A run directory holds run.json (written by elo.sh when the run starts: commit,
time control, Stockfish version...) and one sf<level>.pgn per Stockfish level.

The rating is the maximum-likelihood fit of all games together, with each
Stockfish level counted at its UCI_Elo value and a draw as half a win. The
error bar is the 95% interval from the Fisher information. That's slightly
too wide, since draws carry less variance than wins and losses.
"""

import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

ENGINE = "SoberChess"
SF_FLOOR = 1320  # Stockfish's lowest UCI_Elo


def results(run_dir):
    """{level: [wins, draws, losses]} for SoberChess, from the run's PGNs."""
    res = defaultdict(lambda: [0, 0, 0])
    for path in sorted(glob.glob(os.path.join(run_dir, "sf*.pgn"))):
        white = black = None
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r'\[(White|Black|Result) "(.*)"\]', line)
                if not m:
                    continue
                tag, val = m.groups()
                if tag == "White":
                    white = val
                elif tag == "Black":
                    black = val
                elif val in ("1-0", "0-1", "1/2-1/2") and white and black:
                    sober_white = white == ENGINE
                    level = int((black if sober_white else white)[2:])
                    if val == "1/2-1/2":
                        res[level][1] += 1
                    elif (val == "1-0") == sober_white:
                        res[level][0] += 1
                    else:
                        res[level][2] += 1
                    white = black = None
    return dict(res)


def expected(r, opp):
    return 1 / (1 + 10 ** ((opp - r) / 400))


def fit(res):
    """(rating, 95% half-width), or None when every game was won or lost."""
    points = sum(w + d / 2 for w, d, l in res.values())
    games = sum(w + d + l for w, d, l in res.values())
    if points in (0, games):
        return None

    def loglik(r):
        s = 0.0
        for level, (w, d, l) in res.items():
            e = min(max(expected(r, level), 1e-12), 1 - 1e-12)
            pts, n = w + d / 2, w + d + l
            s += pts * math.log(e) + (n - pts) * math.log(1 - e)
        return s

    lo, hi = 0.0, 4000.0
    for _ in range(200):  # golden-section search; loglik is concave in r
        a, b = hi - (hi - lo) / 1.618, lo + (hi - lo) / 1.618
        if loglik(a) < loglik(b):
            lo = a
        else:
            hi = b
    r = (lo + hi) / 2
    k = math.log(10) / 400
    info = sum((w + d + l) * expected(r, lv) * (1 - expected(r, lv)) * k * k for lv, (w, d, l) in res.items())
    return r, 1.96 / math.sqrt(info)


def level_rows(res):
    rows = []
    for level in sorted(res):
        w, d, l = res[level]
        n = w + d + l
        p = (w + d / 2) / n
        est = None if p in (0, 1) else round(level - 400 * math.log10(1 / p - 1))
        rows.append({"stockfish": level, "games": n, "wins": w, "draws": d, "losses": l,
                     "score": round(100 * p, 1), "estimate": est})
    return rows


def cmd_fit(run_dir):
    res = results(run_dir)
    if not res:
        sys.exit(f"no finished games in {run_dir}")
    meta = {}
    if os.path.exists(os.path.join(run_dir, "run.json")):
        with open(os.path.join(run_dir, "run.json")) as f:
            meta = json.load(f)

    rows = level_rows(res)
    print(f"\n{'opponent':>10} {'games':>6} {'W-D-L':>12} {'score':>7} {'est. Elo':>9}")
    for r in rows:
        est = "—" if r["estimate"] is None else r["estimate"]
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        print(f"{'SF' + str(r['stockfish']):>10} {r['games']:>6} {wdl:>12} {r['score']:>6.1f}% {est:>9}")

    result = fit(res)
    games = sum(r["games"] for r in rows)
    if result is None:
        won = all(r["losses"] == 0 and r["draws"] == 0 for r in rows)
        sys.exit(f"\n{ENGINE} {'won' if won else 'lost'} every game: "
                 f"{'raise' if won else 'lower'} LEVELS to get a rating.")
    rating, ci = result
    print(f"\n{ENGINE} ≈ {rating:.0f} ± {ci:.0f} (95%), {games} games, "
          f"Stockfish UCI_Elo scale (≈ CCRL 40/4)")
    if rating < SF_FLOOR + 100:
        print("note: near Stockfish's 1320 floor, so the estimate is unreliable down here")

    summary = dict(meta, rating=round(rating), ci95=round(ci), games=games, levels=rows)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


def cmd_history(docs_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "elo", "*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: r["id"])

    out = ["# Playing strength", "",
           "<!-- Generated by `scripts/elo.sh --history` from docs/elo/*.json. Edit those, not this. -->", ""]
    if not runs:
        out += ["No runs recorded yet. Run `scripts/elo.sh`."]
    else:
        latest = runs[-1]
        out += [
            f"**Latest: {latest['rating']} ± {latest['ci95']}** "
            f"({latest['games']} games, {latest['date']}, commit `{latest['commit']}`).",
            "",
            "Ratings are on Stockfish's `UCI_Elo` scale, which Stockfish calibrates at 120s+1s and anchors to CCRL 40/4: only runs at 120+1 are on that scale; shorter runs are quick looks.",
            "Each run plays SoberChess against Stockfish limited to a few Elo levels, then fits one",
            "rating to all games. ± is the 95% interval: two runs whose intervals overlap may not",
            "really differ. To measure whether a change helped, an SPRT test against the previous",
            "version is far more sensitive (see [TOOLS.md](TOOLS.md#measuring-strength)).",
            "",
        ]
        if len(runs) > 1:
            labels = ", ".join(f'"{r["commit"][:7]}"' for r in runs)
            ys = ", ".join(str(r["rating"]) for r in runs)
            lo = min(r["rating"] - r["ci95"] for r in runs) // 50 * 50
            hi = -(-max(r["rating"] + r["ci95"] for r in runs) // 50) * 50
            out += ["```mermaid", "xychart-beta", '    title "Rating by commit"',
                    f"    x-axis [{labels}]", f'    y-axis "Elo" {lo} --> {hi}', f"    line [{ys}]", "```", ""]
        out += ["| Date | Commit | Version | Rating | Games | Time control | Note |",
                "| --- | --- | --- | ---: | ---: | --- | --- |"]
        for r in reversed(runs):
            commit = r["commit"] + (" (uncommitted changes)" if r.get("dirty") else "")
            out.append(f"| {r['date']} | `{commit}` | {r.get('version', '')} | **{r['rating']}** ± {r['ci95']} "
                       f"| {r['games']} | {r['tc']} | {r.get('note', '').replace('|', chr(92) + '|')} |")
        out += ["", "## Runs", ""]
        for r in reversed(runs):
            out += [f"### {r['date']} · `{r['commit']}` · {r['rating']} ± {r['ci95']}", "",
                    f"{r.get('stockfish_version', 'Stockfish')}, time control {r['tc']}, "
                    f"hash {r.get('hash', '?')} MB, opening book `{r.get('book', '?')}`, "
                    f"{r.get('concurrency', '?')} games at a time.", "",
                    "| Opponent | Games | W-D-L | Score | Implied Elo |", "| --- | ---: | ---: | ---: | ---: |"]
            for lv in r["levels"]:
                est = "—" if lv["estimate"] is None else lv["estimate"]
                out.append(f"| Stockfish @ {lv['stockfish']} | {lv['games']} | "
                           f"{lv['wins']}-{lv['draws']}-{lv['losses']} | {lv['score']}% | {est} |")
            out.append("")
    with open(os.path.join(docs_dir, "ELO.md"), "w") as f:
        f.write("\n".join(out).rstrip() + "\n")
    print(f"wrote {os.path.join(docs_dir, 'ELO.md')} ({len(runs)} runs)")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("fit", "history"):
        sys.exit(__doc__)
    {"fit": cmd_fit, "history": cmd_history}[sys.argv[1]](sys.argv[2])
