#!/usr/bin/env bash
# Builds the lab: the engine's src/ compiled to WebAssembly with tracing hooks on,
# copied next to lab/www/index.html.
#
#   lab/build.sh            build
#   lab/build.sh serve      build, then serve on http://localhost:8000
set -euo pipefail
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown \
    || rustup target add wasm32-unknown-unknown

cargo build --release --manifest-path "$LAB/Cargo.toml"
cp "$LAB/target/wasm32-unknown-unknown/release/sober_lab.wasm" "$LAB/www/sober_lab.wasm"
echo "Built lab/www/sober_lab.wasm"

if [[ "${1:-}" == "serve" ]]; then
    echo "Open http://localhost:8000 (Ctrl-C to stop)"
    python3 -m http.server --directory "$LAB/www" 8000
fi
