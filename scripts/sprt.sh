#!/usr/bin/env bash
# Did my change help? Plays the working tree against an earlier version in an
# SPRT match (fastchess) until the result is clear.
#
#   scripts/sprt.sh [base-ref]           gain test: new vs base (default base: master,
#                                        or HEAD when you're on master)
#   scripts/sprt.sh --nonreg [base-ref]  non-regression test, for refactors that
#                                        shouldn't change play (speed, cleanup)
#   RUN=<run-id> scripts/sprt.sh         resume a stopped run
#
# The new engine is the working tree as it is, uncommitted changes included.
# Each run lives in .elo/sprt/<date>-<time>-<base>-vs-<new>/ with both binaries,
# the games and the full log. Exit status: 0 = H1 accepted (the change passes),
# 1 = H0 accepted (it fails), 2 = stopped before a result.
#
# Settings (environment):
#   TC           time control, fastchess syntax: base+inc in seconds (default 8+0.08)
#   HASH         hash MB for both engines (default 16)
#   CONCURRENCY  games in parallel (default: number of CPUs)
#   ROUNDS       most game pairs before giving up (default 15000)
#   ELO0, ELO1   SPRT bounds in normalized Elo, to override the mode's
#   NEW_OPTIONS, BASE_OPTIONS
#                fastchess engine settings for one side only, space-separated,
#                e.g. NEW_OPTIONS="option.Threads=4". With these set, the two
#                sides may be the same code (to measure an option itself).
#   NET          a net file both engines load instead of their built-in net:
#                copied into the run directory as sober.nnue, which the engine
#                finds next to itself. Use it to test a new net (same code on
#                both sides plus NEW_OPTIONS=option.EvalFile=...), or against a
#                commit from before nets were built in (before PR #50), which
#                would otherwise use its hand-written evaluation.
#
# Modes (bounds are a common choice, not derived; see docs/TOOLS.md):
#   gain     elo0=0  elo1=5   H1 = the change gains Elo
#   nonreg   elo0=-5 elo1=0   H1 = the change loses less than a few Elo

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ELO_DIR:-$ROOT/.elo}"
RUNS="$OUT/sprt"
mkdir -p "$RUNS"

MODE=gain
if [[ "${1:-}" == "--nonreg" ]]; then
    MODE=nonreg
    shift
fi
case "${1:-}" in
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    -*) sed -n '2,25p' "$0"; exit 2 ;;
esac

TC="${TC:-8+0.08}"
HASH="${HASH:-16}"
CONCURRENCY="${CONCURRENCY:-$(nproc)}"
ROUNDS="${ROUNDS:-15000}"
if [[ $MODE == gain ]]; then
    ELO0="${ELO0:-0}" ELO1="${ELO1:-5}"
else
    ELO0="${ELO0:--5}" ELO1="${ELO1:-0}"
fi

command -v fastchess >/dev/null || { echo "fastchess not on PATH" >&2; exit 1; }

BOOK="$OUT/8moves_v3.pgn"
if [[ ! -f "$BOOK" ]]; then
    echo "Downloading opening book..."
    curl -sSLf -o "$OUT/book.zip" https://github.com/official-stockfish/books/raw/master/8moves_v3.pgn.zip
    unzip -o -q "$OUT/book.zip" -d "$OUT"
    rm "$OUT/book.zip"
fi

# Prints the bench node count: same count = same search, so a refactor that
# keeps it changed nothing but speed.
bench_nodes() {
    "$1" bench | sed -n 's/^\([0-9]*\) nodes .*/\1/p'
}

if [[ -n "${RUN:-}" ]]; then
    DIR="$RUNS/$RUN"
    [[ -f "$DIR/run.env" ]] || { echo "no run '$RUN' in $RUNS" >&2; exit 1; }
    # shellcheck source=/dev/null
    source "$DIR/run.env"
    echo "Resuming $RUN: $NEW_NAME vs $BASE_NAME ($MODE, [$ELO0, $ELO1], tc $TC)"
    RESUME=true
else
    if [[ -z "${1:-}" ]]; then
        if [[ "$(git -C "$ROOT" branch --show-current)" == master ]]; then
            BASE_REF=HEAD
        else
            BASE_REF=master
        fi
    else
        BASE_REF="$1"
    fi
    BASE_COMMIT="$(git -C "$ROOT" rev-parse --short "$BASE_REF^{commit}")"
    NEW_COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)"
    DIRTY=""
    [[ -z "$(git -C "$ROOT" status --porcelain -- src Cargo.toml Cargo.lock build.rs)" ]] || DIRTY=-dirty
    BASE_NAME="base-$BASE_COMMIT"
    NEW_NAME="new-$NEW_COMMIT$DIRTY"
    if [[ "$BASE_COMMIT" == "$NEW_COMMIT" && -z "$DIRTY" && -z "${NEW_OPTIONS:-}${BASE_OPTIONS:-}" ]]; then
        echo "base ($BASE_REF) and the working tree are the same code; nothing to test" >&2
        exit 2
    fi

    DIR="$RUNS/$(date +%Y%m%d-%H%M%S)-$BASE_COMMIT-vs-$NEW_COMMIT$DIRTY"
    mkdir -p "$DIR"

    # Build the base in a temporary worktree. Its target directory is kept in
    # .elo/ so the next build of a base is incremental.
    echo "Building base ($BASE_REF = $BASE_COMMIT)..."
    WORKTREE="$(mktemp -d)"
    trap 'git -C "$ROOT" worktree remove --force "$WORKTREE" 2>/dev/null || true; rm -rf "$WORKTREE"' EXIT
    git -C "$ROOT" worktree add --quiet --detach "$WORKTREE" "$BASE_COMMIT"
    CARGO_TARGET_DIR="$OUT/base-target" cargo build --release --quiet --manifest-path "$WORKTREE/Cargo.toml"
    cp "$OUT/base-target/release/sober-chess" "$DIR/base"

    echo "Building new (working tree)..."
    cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
    # Copied, so rebuilding during the match doesn't swap the engine mid-test.
    cp "$ROOT/target/release/sober-chess" "$DIR/new"
    [[ -n "${NET:-}" ]] && cp "$NET" "$DIR/sober.nnue"

    BASE_BENCH="$(bench_nodes "$DIR/base")"
    NEW_BENCH="$(bench_nodes "$DIR/new")"
    cat >"$DIR/run.env" <<EOF
MODE=$MODE
BASE_NAME=$BASE_NAME
NEW_NAME=$NEW_NAME
TC=$TC
HASH=$HASH
ELO0=$ELO0
ELO1=$ELO1
NEW_OPTIONS="${NEW_OPTIONS:-}"
BASE_OPTIONS="${BASE_OPTIONS:-}"
BASE_BENCH=$BASE_BENCH
NEW_BENCH=$NEW_BENCH
EOF
    echo
    echo "Run:   $(basename "$DIR")"
    echo "Test:  $NEW_NAME vs $BASE_NAME, $MODE [$ELO0, $ELO1], tc $TC, hash $HASH MB, $CONCURRENCY at a time"
    [[ -z "${NEW_OPTIONS:-}${BASE_OPTIONS:-}" ]] || echo "Options: new [${NEW_OPTIONS:-}], base [${BASE_OPTIONS:-}]"
    if [[ "$BASE_BENCH" == "$NEW_BENCH" ]]; then
        echo "Bench: both $BASE_BENCH nodes, so the search is unchanged"
    else
        echo "Bench: base $BASE_BENCH nodes, new $NEW_BENCH nodes, so the search changed"
    fi
    RESUME=false
fi
echo

# fastchess saves its state to config.json in the run directory every 20
# games; resuming loads everything from there.
play() {
    if [[ $RESUME == true ]]; then
        fastchess -config file=config.json
        return
    fi
    fastchess \
        -engine name="$NEW_NAME" cmd="$DIR/new" ${NEW_OPTIONS:-} \
        -engine name="$BASE_NAME" cmd="$DIR/base" ${BASE_OPTIONS:-} \
        -each proto=uci tc="$TC" option.Hash="$HASH" \
        -openings file="$BOOK" format=pgn order=random \
        -rounds "$ROUNDS" -repeat -concurrency "$CONCURRENCY" \
        -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 model=normalized \
        -draw movenumber=40 movecount=8 score=10 \
        -resign movecount=3 score=800 twosided=true \
        -maxmoves 250 -recover \
        -ratinginterval 50 \
        -pgnout file="$DIR/games.pgn" append=true
}

# Ctrl-C stops fastchess, which saves its state and exits; this script then
# carries on to print how to resume. (A trap with a command, not an empty one,
# so fastchess still gets the signal.)
trap 'true' INT
set +e
(cd "$DIR" && play 2>&1 | tee -a "$DIR/fastchess.log" \
    | grep --line-buffered -E '^(Results of|Elo:|LLR:|Games:|SPRT)')
set -e

echo
echo "Log: $DIR/fastchess.log"
if grep -q "H1 was accepted" "$DIR/fastchess.log"; then
    if [[ $MODE == gain ]]; then
        echo "PASS: H1 accepted, the change gains Elo."
    else
        echo "PASS: H1 accepted, the change is no worse."
    fi
    exit 0
elif grep -q "H0 was accepted" "$DIR/fastchess.log"; then
    echo "FAIL: H0 accepted, the change doesn't $([[ $MODE == gain ]] && echo gain Elo || echo hold up)."
    exit 1
fi
echo "No result yet. Resume with: RUN=$(basename "$DIR") scripts/sprt.sh"
exit 2
