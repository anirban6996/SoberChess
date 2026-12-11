mod bench;
mod bitboard;
mod board;
mod eval;
mod movegen;
mod moves;
mod nnue;
mod piece;
mod search;
mod strength;
mod time;
mod tt;
mod uci;
mod zobrist;

use std::io;
use std::sync::{Arc, Mutex};

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    bitboard::init();
    match args.first().map(String::as_str) {
        None | Some("uci") => uci::run(io::stdin().lock(), Arc::new(Mutex::new(io::stdout()))),
        Some("bench") => {
            let depth = match args.get(1).map(|d| d.parse::<i32>()) {
                None => bench::DEFAULT_DEPTH,
                Some(Ok(d)) if d > 0 => d,
                Some(_) => {
                    eprintln!("usage: sober-chess bench [depth]");
                    std::process::exit(2);
                }
            };
            bench::run(depth);
            Ok(())
        }
        Some(other) => {
            eprintln!("unknown command '{other}' (expected nothing, 'uci' or 'bench [depth]')");
            std::process::exit(2);
        }
    }
}
