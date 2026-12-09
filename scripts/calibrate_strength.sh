#!/usr/bin/env bash
# Measure the rating of each Skill Level, so UCI_Elo means something.
#
#   scripts/calibrate_strength.sh            play the matches, then fit
#   scripts/calibrate_strength.sh --fit      fit again from the games already played
#
# Stockfish's UCI_Elo only goes down to 1320, but the weakest levels are below
# that. So levels also play each other (L1 vs L5, L5 vs L10), and one fit rates
# every player at once with the Stockfish players pinned to their UCI_Elo.
# L1 gets its rating through the chain L1 -> L5 -> Stockfish.
#
# The fit prints a new ELO_BY_LEVEL table to paste into src/strength.rs.
#
# Settings (environment):
#   PAIRS        matches to play, as A:B; L<n> is SoberChess at Skill Level n,
#                SF<elo> is Stockfish at that UCI_Elo
#   ROUNDS       game pairs per match (each pair = one opening, both colours)
#   TC           time control (default 10+0.1, the same as scripts/elo.sh)
#   CONCURRENCY  games in parallel (default: number of CPUs)
#   SF           Stockfish binary

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${CALIBRATE_DIR:-$ROOT/.elo/strength}"
mkdir -p "$DIR"

if [[ "${1:-}" == "--fit" ]]; then
    exec python3 "$ROOT/scripts/strength_fit.py" "$DIR"
fi

PAIRS="${PAIRS:-L1:L5 L1:SF1320 L5:SF1320 L5:L10 L10:SF1320 L10:SF1600 L15:SF1600 L15:SF1900 L19:SF1900 L19:SF2200}"
ROUNDS="${ROUNDS:-30}"
TC="${TC:-10+0.1}"
CONCURRENCY="${CONCURRENCY:-$(nproc)}"

if [[ -z "${SF:-}" ]]; then
    SF="$(command -v stockfish || ls "$HOME"/Dev/stockfish/stockfish* 2>/dev/null | head -n 1)"
fi
[[ -x "$SF" ]] || { echo "Stockfish not found; set SF=/path/to/stockfish" >&2; exit 1; }
BOOK="$ROOT/.elo/8moves_v3.pgn"
[[ -f "$BOOK" ]] || { echo "no opening book; run scripts/elo.sh once to download it" >&2; exit 1; }

cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
SOBER="$ROOT/target/release/sober-chess"

# Sets ARGS to the fastchess -engine arguments for one player name. An array,
# because the option name "Skill Level" contains a space.
engine_args() {
    case "$1" in
        L*) ARGS=("name=$1" "cmd=$SOBER" "option.Skill Level=${1#L}") ;;
        SF*) ARGS=("name=$1" "cmd=$SF" option.UCI_LimitStrength=true "option.UCI_Elo=${1#SF}" option.Threads=1) ;;
        *) echo "unknown player '$1'" >&2; exit 1 ;;
    esac
}

for pair in $PAIRS; do
    a="${pair%%:*}" b="${pair##*:}"
    echo "=== $a vs $b: $((ROUNDS * 2)) games, tc $TC ==="
    engine_args "$a"; ea=("${ARGS[@]}")
    engine_args "$b"; eb=("${ARGS[@]}")
    (cd "$DIR" && fastchess \
        -engine "${ea[@]}" -engine "${eb[@]}" \
        -each proto=uci tc="$TC" option.Hash=16 \
        -openings file="$BOOK" format=pgn order=random \
        -rounds "$ROUNDS" -repeat -concurrency "$CONCURRENCY" \
        -draw movenumber=40 movecount=8 score=10 \
        -resign movecount=3 score=800 twosided=true \
        -maxmoves 250 -recover \
        -pgnout file="$DIR/$a-$b.pgn" append=true \
        2>&1 | grep --line-buffered -E '^(Results of|Elo:|Games:)' || true)
done

python3 "$ROOT/scripts/strength_fit.py" "$DIR"
