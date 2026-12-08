//! `sober-chess bench [depth]`: searches a fixed set of positions to a fixed depth
//! and prints the total node count and speed.
//!
//! The node count is deterministic, so it works as a quick regression check:
//! a change that shouldn't affect the search (a refactor, a speed-up) must leave
//! it unchanged, and an eval or search tweak will change it.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use crate::board::{Board, START_FEN};
use crate::search::Searcher;
use crate::time::Limits;

pub const DEFAULT_DEPTH: i32 = 6;
const HASH_MB: usize = 16;

const POSITIONS: [&str; 8] = [
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 8",
    "2r3k1/5pp1/p2p3p/1p1Pp3/4P3/1P3P2/P5PP/2R3K1 w - - 0 30",
    "8/5k2/8/3K4/8/4P3/8/8 w - - 0 1",
];

pub fn run(depth: i32) {
    let mut total_nodes = 0;
    let start = Instant::now();

    for (i, fen) in POSITIONS.iter().enumerate() {
        let board = Board::from_fen(fen).expect("bench FEN is valid");
        // A fresh searcher per position keeps the node count reproducible.
        let mut searcher = Searcher::new(HASH_MB, Arc::new(AtomicBool::new(false)));
        let limits = Limits {
            depth: Some(depth),
            ..Limits::default()
        };
        let mut nodes = 0;
        let best = searcher.search(&board, &[], &limits, |r| nodes = r.nodes);
        let best = best.map_or("none".to_string(), |m| m.to_string());
        println!("Position {:>2}: {best:<6} {nodes:>10} nodes", i + 1);
        total_nodes += nodes;
    }

    let millis = start.elapsed().as_millis().max(1) as u64;
    println!("\n{total_nodes} nodes {} nps", total_nodes * 1000 / millis);
}
