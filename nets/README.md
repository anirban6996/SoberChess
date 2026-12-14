# Nets

The neural network built into the engine (`include_bytes!` in `src/nnue.rs`).
`EvalFile` loads a different one in its place.

| File | Net | Trained | License |
|---|---|---|---|
| `net-v2.0.nnue` | v2.0: 768 → 2×128 → 1 | from random weights on 300,000 SoberChess self-play games: [docs/NNUE-V2.0.md](../docs/NNUE-V2.0.md), data and net in the release [`data-nnue-v2.0`](https://github.com/anirban6996/SoberChess/releases/tag/data-nnue-v2.0) | CC0 1.0 (the engine's code is GPL-3.0) |

`SHA256SUMS` holds each file's checksum, which CI checks. The file format is
described in `src/nnue.rs` (`Network::to_bytes`).

To change the built-in net: add the new file here, point `BUILT_IN_BYTES` and
`BUILT_IN_NAME` in `src/nnue.rs` at it, update `SHA256SUMS`, and SPRT the
result against the previous net. Old nets stay in their data releases, so
only the current one needs to be here.
