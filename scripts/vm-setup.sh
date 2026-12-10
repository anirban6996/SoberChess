#!/usr/bin/env bash
# Prepares a fresh Ubuntu VM to run SoberChess's long jobs (datagen, tune,
# SPRT). Runs ON the VM, from the copied repo; safe to run again.
#
#   From your machine:
#     rsync -az --exclude target --exclude .elo --exclude .git ./ ubuntu@<ip>:SoberChess/
#     ssh ubuntu@<ip> 'SoberChess/scripts/vm-setup.sh'
#
# Installs build tools, Rust (rustup, stable) and fastchess (built from
# source), builds SoberChess, then times a short datagen run so you can plan
# the real one.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "== System packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    build-essential git curl unzip python3 tmux >/dev/null

echo "== Rust"
if ! command -v cargo >/dev/null && [[ ! -x "$HOME/.cargo/bin/cargo" ]]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
# shellcheck source=/dev/null
source "$HOME/.cargo/env"
rustc --version

echo "== fastchess"
if ! command -v fastchess >/dev/null; then
    rm -rf "$HOME/fastchess-src"
    git clone -q --depth 1 https://github.com/Disservin/fastchess "$HOME/fastchess-src"
    make -C "$HOME/fastchess-src" -j"$(nproc)" >/dev/null
    sudo install -m 755 "$HOME/fastchess-src/fastchess" /usr/local/bin/fastchess
fi
fastchess --version | head -n 1

echo "== SoberChess"
cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
"$ROOT/target/release/sober-chess" bench | tail -n 1

echo "== Speed check: 100 games of datagen on all $(nproc) threads"
mkdir -p "$ROOT/data"
start=$(date +%s)
"$ROOT/target/release/sober-chess" datagen 100 "$ROOT/data/speedcheck.txt" threads="$(nproc)" 2>&1 | tail -n 1
end=$(date +%s)
positions=$(wc -l <"$ROOT/data/speedcheck.txt")
echo "$positions positions in $((end - start)) s"
rm "$ROOT/data/speedcheck.txt"
