#!/usr/bin/env bash
# Measure SoberChess's rating by playing it against strength-limited Stockfish
# (UCI_LimitStrength / UCI_Elo, which Stockfish fitted in 2023 to games
# against Stash versions rated on CCRL Blitz), and keep a history of results
# in docs/ELO.md. docs/ELO-METHOD.md says how far to trust this scale.
#
# The default time control is CCRL Blitz's, 120+1. A shorter TC (e.g.
# TC=10+0.1) is fine for a quick look, but label it as such: it isn't
# comparable.
#
#   scripts/elo.sh                         play a new run, then report and save it
#   NOTE="null-move pruning" scripts/elo.sh   same, with a note for the history table
#   RUN=<run-id> scripts/elo.sh            play more games into an existing run
#   scripts/elo.sh --report [run-id]       re-fit a run (default: the latest)
#   scripts/elo.sh --save [run-id]         copy a run's summary into docs/elo/ and rebuild docs/ELO.md
#   scripts/elo.sh --history               rebuild docs/ELO.md from docs/elo/*.json
#
# Each run lives in .elo/runs/<date>-<time>-<commit>/ with its PGNs, logs and
# run.json (settings). A finished run is saved to docs/elo/<run-id>.json, which
# is committed, so docs/ELO.md shows the rating of every version you measured.
#
# Settings (environment):
#   SF           Stockfish binary (default: `stockfish` on PATH, else ~/Dev/stockfish/...)
#   LEVELS       Stockfish UCI_Elo values to play (1320..3190); pick ones where
#                SoberChess scores 25-75%, around its last rating
#   ROUNDS       game pairs per level (each pair = one opening, both colours)
#   TC           time control, fastchess syntax: base+inc in seconds (default
#                120+1, CCRL Blitz's time control)
#   CONCURRENCY  games in parallel (default: number of CPUs)
#   HASH         hash MB for both engines
#   NOTE         short text for the history table: what changed in this version
#
# The error bar is roughly ±700/sqrt(games) Elo: 300 games give about ±40.
# At 120+1, 300 games take about 2.5 hours at 8 games in parallel.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ELO_DIR:-$ROOT/.elo}"
RUNS="$OUT/runs"
DOCS="${ELO_DOCS:-$ROOT/docs}"
REPORT="$ROOT/scripts/elo_report.py"
mkdir -p "$RUNS"

LEVELS="${LEVELS:-1900 2100 2300}"
ROUNDS="${ROUNDS:-50}"
TC="${TC:-120+1}"
CONCURRENCY="${CONCURRENCY:-$(nproc)}"
HASH="${HASH:-64}"
NOTE="${NOTE:-}"

latest_run() {
    ls -1 "$RUNS" 2>/dev/null | sort | tail -n 1
}

run_dir() {
    local id="${1:-$(latest_run)}"
    [[ -n "$id" && -d "$RUNS/$id" ]] || { echo "no run '${id}' in $RUNS" >&2; exit 1; }
    echo "$RUNS/$id"
}

save() {
    local dir
    dir="$(run_dir "${1:-}")"
    python3 "$REPORT" fit "$dir" >/dev/null
    mkdir -p "$DOCS/elo"
    cp "$dir/summary.json" "$DOCS/elo/$(basename "$dir").json"
    python3 "$REPORT" history "$DOCS"
}

case "${1:-}" in
    --report) python3 "$REPORT" fit "$(run_dir "${2:-}")"; exit ;;
    --save) save "${2:-}"; exit ;;
    --history) python3 "$REPORT" history "$DOCS"; exit ;;
    "") ;;
    *) sed -n '2,15p' "$0"; exit 2 ;;
esac

if [[ -z "${SF:-}" ]]; then
    if command -v stockfish >/dev/null; then
        SF="$(command -v stockfish)"
    else
        SF="$HOME/Dev/stockfish/stockfish-linux-x86-64-universal"
    fi
fi
[[ -x "$SF" ]] || { echo "Stockfish not found at $SF (set SF=...)" >&2; exit 1; }
command -v fastchess >/dev/null || { echo "fastchess not on PATH" >&2; exit 1; }

BOOK="$OUT/8moves_v3.pgn"
if [[ ! -f "$BOOK" ]]; then
    echo "Downloading opening book..."
    curl -sSLf -o "$OUT/book.zip" https://github.com/official-stockfish/books/raw/master/8moves_v3.pgn.zip
    unzip -o -q "$OUT/book.zip" -d "$OUT"
    rm "$OUT/book.zip"
fi

echo "Building SoberChess..."
cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
SOBER="$ROOT/target/release/sober-chess"

# A new run, named after the time and the commit being measured.
COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)"
DIRTY=false
[[ -z "$(git -C "$ROOT" status --porcelain -- src Cargo.toml)" ]] || DIRTY=true
if [[ -n "${RUN:-}" ]]; then
    DIR="$(run_dir "$RUN")"
else
    DIR="$RUNS/$(date +%Y%m%d-%H%M%S)-$COMMIT$([[ $DIRTY == true ]] && echo -dirty)"
    mkdir -p "$DIR"
    SF_NAME="$(printf 'uci\nquit\n' | "$SF" | sed -n 's/^id name //p' | head -n 1)"
    VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -n 1)"
    ID="$(basename "$DIR")" DATE="$(date +%Y-%m-%d)" COMMIT="$COMMIT" DIRTY="$DIRTY" VERSION="$VERSION" \
    SF_NAME="$SF_NAME" TC="$TC" HASH="$HASH" CONCURRENCY="$CONCURRENCY" NOTE="$NOTE" \
        python3 -c '
import json, os, sys
e = os.environ
json.dump({"id": e["ID"], "date": e["DATE"], "commit": e["COMMIT"], "dirty": e["DIRTY"] == "true",
           "version": e["VERSION"], "stockfish_version": e["SF_NAME"], "tc": e["TC"], "hash": int(e["HASH"]),
           "concurrency": int(e["CONCURRENCY"]), "book": "8moves_v3.pgn", "note": e["NOTE"]},
          open(sys.argv[1], "w"), indent=1)' "$DIR/run.json"
fi
echo "Run: $(basename "$DIR")$([[ $DIRTY == true ]] && echo '  (src/ has uncommitted changes)')"

for lvl in $LEVELS; do
    echo
    echo "=== SoberChess vs Stockfish @ UCI_Elo $lvl: $((ROUNDS * 2)) games, tc $TC ==="
    # fastchess writes a resume file (config.json) into the working directory.
    (cd "$DIR" && fastchess \
        -engine name=SoberChess cmd="$SOBER" \
        -engine name="SF$lvl" cmd="$SF" option.UCI_LimitStrength=true option.UCI_Elo="$lvl" option.Threads=1 \
        -each proto=uci tc="$TC" option.Hash="$HASH" \
        -openings file="$BOOK" format=pgn order=random \
        -rounds "$ROUNDS" -repeat -concurrency "$CONCURRENCY" \
        -draw movenumber=40 movecount=8 score=10 \
        -resign movecount=3 score=800 twosided=true \
        -maxmoves 250 -recover \
        -ratinginterval 20 \
        -pgnout file="$DIR/sf$lvl.pgn" append=true \
        2>&1 | tee -a "$DIR/sf$lvl.log" \
        | grep --line-buffered -E '^(Finished game|Results of|Elo:|Games:)' || true)
done

python3 "$REPORT" fit "$DIR"
save "$(basename "$DIR")"
echo "Commit docs/elo/ and docs/ELO.md to keep this result."
