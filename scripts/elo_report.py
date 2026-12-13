#!/usr/bin/env python3
"""Rating reports for scripts/elo.sh.

    elo_report.py fit <run-dir>          print the fit for one run, write <run-dir>/summary.json
    elo_report.py gauntlet <run-dir>     the same for a CCRL Blitz gauntlet run
    elo_report.py history <docs-dir>     rebuild docs/ELO.md from docs/elo/*.json

Two kinds of run, two rating scales (docs/ELO-METHOD.md explains both):

- Stockfish UCI_Elo (`fit`): elo.sh plays Stockfish limited to a few UCI_Elo
  levels. A run directory holds run.json (written by elo.sh when the run
  starts: commit, time control, Stockfish version...) and one sf<level>.pgn
  per level.
- CCRL Blitz (`gauntlet`): a fastchess gauntlet against engines rated on the
  CCRL Blitz list. The run directory holds the gauntlet's PGNs (*.pgn) and a
  run.json naming each opponent's CCRL Blitz rating ("opponents") and any
  Stockfish UCI_Elo opponents ("stockfish", reported on that scale instead).

Either way the rating is the maximum-likelihood fit of all games together,
with each opponent counted at its fixed rating and a draw as half a win. The
error bar is the 95% interval from the Fisher information. That's slightly
too wide, since draws carry less variance than wins and losses, and it leaves
out the uncertainty of the opponents' own ratings.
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
          f"Stockfish UCI_Elo scale")
    if rating < SF_FLOOR + 100:
        print("note: near Stockfish's 1320 floor, so the estimate is unreliable down here")

    summary = dict(meta, rating=round(rating), ci95=round(ci), games=games, levels=rows)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


def gauntlet_results(run_dir, engine_prefix):
    """{opponent: [wins, draws, losses]} for the engine whose name starts with
    engine_prefix, and {opponent: wins by forfeit} (the opponent lost on time or
    its program quit mid-game), from the run's PGNs."""
    res, forfeits = defaultdict(lambda: [0, 0, 0]), defaultdict(int)
    for path in sorted(glob.glob(os.path.join(run_dir, "*.pgn"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            games = f.read().split("[Event ")[1:]
        for g in games:
            tags = dict(re.findall(r'\[(White|Black|Result) "(.*?)"\]', g))
            result = tags.get("Result")
            if result not in ("1-0", "0-1", "1/2-1/2"):
                continue
            if tags["White"].startswith(engine_prefix):
                opp, white = tags["Black"], True
            elif tags["Black"].startswith(engine_prefix):
                opp, white = tags["White"], False
            else:
                continue
            if result == "1/2-1/2":
                res[opp][1] += 1
            elif (result == "1-0") == white:
                res[opp][0] += 1
                if "loses on time" in g or "disconnects" in g:
                    forfeits[opp] += 1
            else:
                res[opp][2] += 1
    return dict(res), dict(forfeits)


def opponent_rows(res, ratings):
    rows = []
    for opp in sorted(res, key=lambda o: ratings.get(o, 0)):
        w, d, l = res[opp]
        n = w + d + l
        p = (w + d / 2) / n
        est = None if p in (0, 1) or opp not in ratings else round(ratings[opp] - 400 * math.log10(1 / p - 1))
        rows.append({"opponent": opp, "rating": ratings.get(opp), "games": n, "wins": w, "draws": d,
                     "losses": l, "score": round(100 * p, 1), "estimate": est})
    return rows


def cmd_gauntlet(run_dir):
    with open(os.path.join(run_dir, "run.json")) as f:
        meta = json.load(f)
    ccrl = {name: o["ccrl"] for name, o in meta["opponents"].items()}
    sf = meta.get("stockfish", {})
    res, forfeits = gauntlet_results(run_dir, meta.get("engine", ENGINE))
    if not res:
        sys.exit(f"no finished games in {run_dir}")

    def fit_on(ratings, res):
        by_rating = defaultdict(lambda: [0, 0, 0])
        for opp, wdl in res.items():
            if opp in ratings:
                by_rating[ratings[opp]] = [a + b for a, b in zip(by_rating[ratings[opp]], wdl)]
        return fit(dict(by_rating)) if by_rating else None

    rows = opponent_rows({o: r for o, r in res.items() if o in ccrl}, ccrl)
    print(f"\n{'opponent':>24} {'CCRL':>5} {'games':>6} {'W-D-L':>12} {'score':>7} {'est.':>6}")
    for r in rows:
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        print(f"{r['opponent']:>24} {r['rating']:>5} {r['games']:>6} {wdl:>12} {r['score']:>6.1f}% "
              f"{r['estimate'] if r['estimate'] is not None else '—':>6}")
    result = fit_on(ccrl, res)
    if result is None:
        sys.exit("no games against CCRL-rated opponents, or every one won or lost")
    rating, ci = result
    games = sum(r["games"] for r in rows)
    print(f"\n{meta.get('engine', ENGINE)} ≈ {rating:.0f} ± {ci:.0f} (95%), {games} games, CCRL Blitz scale")

    # Forfeits by an opponent (time loss, or its program quit) in games the fit
    # counts as our win: the same fit with each counted as a draw instead, to
    # show how much they matter.
    adj = {o: list(wdl) for o, wdl in res.items()}
    for o, k in forfeits.items():
        adj[o][0] -= k
        adj[o][1] += k
    no_forfeits = fit_on(ccrl, adj)
    summary = dict(meta, scale="ccrl-blitz", rating=round(rating), ci95=round(ci), games=games,
                   opponents_info=meta["opponents"], opponents=rows,
                   opponent_time_losses=sum(forfeits.get(o, 0) for o in ccrl),
                   rating_time_losses_as_draws=round(no_forfeits[0]) if no_forfeits else None)
    if forfeits:
        print(f"opponents' forfeits (time, crash): {forfeits}; counted as draws instead: {no_forfeits[0]:.0f}")

    sf_res = {o: r for o, r in res.items() if o in sf}
    if sf_res:
        sf_rows = opponent_rows(sf_res, sf)
        sf_fit = fit_on(sf, res)
        summary["stockfish"] = sf_rows
        if sf_fit:
            summary["uci_elo"], summary["uci_elo_ci95"] = round(sf_fit[0]), round(sf_fit[1])
            print(f"against Stockfish UCI_Elo: {sf_fit[0]:.0f} ± {sf_fit[1]:.0f} "
                  f"({sum(r['games'] for r in sf_rows)} games, UCI_Elo scale)")
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


def cmd_history(docs_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "elo", "*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: r["id"])
    ccrl = [r for r in runs if r.get("scale") == "ccrl-blitz"]
    # UCI_Elo ratings: elo.sh runs, and the Stockfish part of gauntlet runs.
    uci = [dict(r, scale_rating=r["rating"], scale_ci=r["ci95"]) for r in runs if r.get("scale") != "ccrl-blitz"]
    uci += [dict(r, scale_rating=r["uci_elo"], scale_ci=r["uci_elo_ci95"]) for r in ccrl if "uci_elo" in r]
    uci.sort(key=lambda r: r["id"])

    def commit(r):
        return r["commit"] + (" (uncommitted changes)" if r.get("dirty") else "")

    def note(r):
        return r.get("note", "").replace("|", chr(92) + "|")

    out = ["# Playing strength", "",
           "<!-- Generated by `scripts/elo.sh --history` from docs/elo/*.json. Edit those, not this. -->", ""]
    if not runs:
        out += ["No runs recorded yet. Run `scripts/elo.sh`."]
    if ccrl:
        r = ccrl[-1]
        out += [f"**CCRL Blitz estimate: {r['rating']} ± {r['ci95']}** "
                f"({r['games']} games, {r['date']}, version {r.get('version', '?')}, commit `{r['commit']}`).", ""]
    if uci:
        r = uci[-1]
        out += [f"**Stockfish UCI_Elo: {r['scale_rating']} ± {r['scale_ci']}** "
                f"({r['date']}, version {r.get('version', '?')}, commit `{r['commit']}`).", ""]
    if runs:
        out += [
            "Two scales. **CCRL Blitz** is the main one: games at 2 minutes + 1 second against",
            "engines with known ratings on the [CCRL Blitz list](https://computerchess.org.uk/ccrl/404/).",
            "**Stockfish UCI_Elo** is a rougher second opinion: games against Stockfish weakened to an",
            "Elo setting. ± is the 95% interval. How each is measured, and how far to trust it, is in",
            "[ELO-METHOD.md](ELO-METHOD.md). To measure whether a change helped, an SPRT test against",
            "the previous version is far more sensitive (see [TOOLS.md](TOOLS.md#measuring-strength)).", ""]
    if ccrl:
        out += ["## CCRL Blitz", "",
                "| Date | Commit | Version | Rating | Games | Time control | Opponents | Note |",
                "| --- | --- | --- | ---: | ---: | --- | ---: | --- |"]
        for r in reversed(ccrl):
            out.append(f"| {r['date']} | `{commit(r)}` | {r.get('version', '')} | **{r['rating']}** ± {r['ci95']} "
                       f"| {r['games']} | {r['tc']} | {len(r['opponents'])} | {note(r)} |")
        out.append("")
    if uci:
        out += ["## Stockfish UCI_Elo", "",
                "| Date | Commit | Version | Rating | Games | Time control | Note |",
                "| --- | --- | --- | ---: | ---: | --- | --- |"]
        for r in reversed(uci):
            games = r["games"] if r.get("scale") != "ccrl-blitz" else sum(x["games"] for x in r["stockfish"])
            out.append(f"| {r['date']} | `{commit(r)}` | {r.get('version', '')} | **{r['scale_rating']}** ± "
                       f"{r['scale_ci']} | {games} | {r['tc']} | {note(r)} |")
        out.append("")
    if runs:
        out += ["## Runs", ""]
    for r in reversed(runs):
        if r.get("scale") == "ccrl-blitz":
            out += [f"### {r['date']} · `{r['commit']}` · CCRL Blitz {r['rating']} ± {r['ci95']}", "",
                    f"Gauntlet at {r['tc']}, {r.get('threads', 1)} thread each, hash {r.get('hash', '?')} MB, "
                    f"opening book `{r.get('book', '?')}` (both colours), {r.get('concurrency', '?')} games at a time"
                    f"{', ' + r['hardware'] if r.get('hardware') else ''}.", "",
                    "| Opponent | CCRL Blitz | Games | W-D-L | Score | Implied rating |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for o in r["opponents"]:
                info = r.get("opponents_info", {}).get(o["opponent"], {})
                ci = f" ± {info['ccrl_ci']}" if "ccrl_ci" in info else ""
                est = "—" if o["estimate"] is None else o["estimate"]
                out.append(f"| {o['opponent']} | {o['rating']}{ci} | {o['games']} | "
                           f"{o['wins']}-{o['draws']}-{o['losses']} | {o['score']}% | {est} |")
            for o in r.get("stockfish", []):
                est = "—" if o["estimate"] is None else o["estimate"]
                out.append(f"| {o['opponent']} (UCI_Elo scale, not in the fit) | {o['rating']} | {o['games']} | "
                           f"{o['wins']}-{o['draws']}-{o['losses']} | {o['score']}% | {est} |")
            out.append("")
            if r.get("opponent_time_losses"):
                out += [f"Opponents lost {r['opponent_time_losses']} games by forfeit (on time, or their program "
                        f"quit mid-game); counted as draws instead, "
                        f"the rating would be {r['rating_time_losses_as_draws']}.", ""]
            if "uci_elo" in r:
                out += [f"Against Stockfish's UCI_Elo: {r['uci_elo']} ± {r['uci_elo_ci95']}.", ""]
        else:
            out += [f"### {r['date']} · `{r['commit']}` · UCI_Elo {r['rating']} ± {r['ci95']}", "",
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
    if len(sys.argv) != 3 or sys.argv[1] not in ("fit", "gauntlet", "history"):
        sys.exit(__doc__)
    {"fit": cmd_fit, "gauntlet": cmd_gauntlet, "history": cmd_history}[sys.argv[1]](sys.argv[2])
