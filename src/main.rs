mod bench;
mod bitboard;
mod board;
mod datagen;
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
        Some("datagen") => datagen::run(&parse_datagen(&args[1..])),
        Some(other) => {
            eprintln!(
                "unknown command '{other}' (expected nothing, 'uci', 'bench [depth]' or 'datagen ...')"
            );
            std::process::exit(2);
        }
    }
}

const DATAGEN_USAGE: &str =
    "usage: sober-chess datagen <games> <out-file> [nodes=5000] [threads=1] [seed=N] [evalfile=<net>]";

/// `datagen <games> <out-file>`, then optional `key=value` settings.
fn parse_datagen(args: &[String]) -> datagen::Settings {
    let fail = |message: &str| -> ! {
        eprintln!("{message}\n{DATAGEN_USAGE}");
        std::process::exit(2);
    };
    let (Some(games), Some(out)) = (args.first(), args.get(1)) else {
        fail("missing arguments");
    };
    let mut settings = datagen::Settings {
        games: games
            .parse()
            .unwrap_or_else(|_| fail("games must be a number")),
        out: out.clone(),
        // origin: guess — from the plan in TODO.md; more nodes = better labels, slower.
        nodes: 5_000,
        threads: 1,
        seed: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64),
        evalfile: None,
        command: format!("sober-chess datagen {}", args.join(" ")),
    };
    for arg in &args[2..] {
        let Some((key, value)) = arg.split_once('=') else {
            fail(&format!("expected key=value, got '{arg}'"));
        };
        let number = || -> u64 {
            value
                .parse()
                .unwrap_or_else(|_| fail(&format!("'{key}' must be a number")))
        };
        match key {
            "nodes" => settings.nodes = number().max(1),
            "threads" => settings.threads = (number() as usize).max(1),
            "seed" => settings.seed = number(),
            "evalfile" => settings.evalfile = Some(value.to_string()),
            _ => fail(&format!("unknown setting '{key}'")),
        }
    }
    settings
}
