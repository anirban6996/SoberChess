mod bench;
mod bitboard;
mod board;
mod datagen;
mod eval;
mod movegen;
mod moves;
mod nnue;
mod nnue_train;
mod piece;
mod search;
mod strength;
mod time;
mod tt;
mod tune;
mod uci;
mod zobrist;

use std::io;
use std::sync::{Arc, Mutex};

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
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
        Some("tune") => tune::run(&parse_tune(&args[1..])),
        Some("nnue-train") => nnue_train::run(&parse_nnue_train(&args[1..])),
        Some(other) => {
            eprintln!(
                "unknown command '{other}' (expected nothing, 'uci', 'bench [depth]', 'datagen ...', 'tune ...' or 'nnue-train ...')"
            );
            std::process::exit(2);
        }
    }
}

const DATAGEN_USAGE: &str =
    "usage: sober-chess datagen <games> <out-file> [nodes=5000] [threads=1] [seed=N]";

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
    };
    for arg in &args[2..] {
        let Some((key, value)) = arg.split_once('=') else {
            fail(&format!("expected key=value, got '{arg}'"));
        };
        let number: u64 = value
            .parse()
            .unwrap_or_else(|_| fail(&format!("'{key}' must be a number")));
        match key {
            "nodes" => settings.nodes = number.max(1),
            "threads" => settings.threads = (number as usize).max(1),
            "seed" => settings.seed = number,
            _ => fail(&format!("unknown setting '{key}'")),
        }
    }
    settings
}

const TUNE_USAGE: &str =
    "usage: sober-chess tune <data-file> [out=src/weights.rs] [epochs=1000] [threads=1] [start=zero|current]";

/// `tune <data-file>`, then optional `key=value` settings.
fn parse_tune(args: &[String]) -> tune::Settings {
    let fail = |message: &str| -> ! {
        eprintln!("{message}\n{TUNE_USAGE}");
        std::process::exit(2);
    };
    let Some(data) = args.first() else {
        fail("missing the data file");
    };
    let mut settings = tune::Settings {
        data: data.clone(),
        out: "src/weights.rs".into(),
        // origin: guess — enough to settle on a million positions; check the error curve.
        epochs: 1000,
        threads: 1,
        start_current: false,
    };
    for arg in &args[1..] {
        let Some((key, value)) = arg.split_once('=') else {
            fail(&format!("expected key=value, got '{arg}'"));
        };
        let number = || {
            value
                .parse::<usize>()
                .unwrap_or_else(|_| fail(&format!("'{key}' must be a number")))
        };
        match key {
            "out" => settings.out = value.into(),
            "epochs" => settings.epochs = number(),
            "threads" => settings.threads = number().max(1),
            "start" => {
                settings.start_current = match value {
                    "zero" => false,
                    "current" => true,
                    _ => fail("start must be 'zero' or 'current'"),
                }
            }
            _ => fail(&format!("unknown setting '{key}'")),
        }
    }
    settings
}

const NNUE_TRAIN_USAGE: &str = "usage: sober-chess nnue-train <data-file> [out=data/nnue.bin] \
[hidden=128] [epochs=10] [batch=16384] [lr=0.001] [result-weight=0.5] [threads=1] [seed=1]";

/// `nnue-train <data-file>`, then optional `key=value` settings.
fn parse_nnue_train(args: &[String]) -> nnue_train::Settings {
    let fail = |message: &str| -> ! {
        eprintln!("{message}\n{NNUE_TRAIN_USAGE}");
        std::process::exit(2);
    };
    let Some(data) = args.first() else {
        fail("missing the data file");
    };
    let mut settings = nnue_train::Settings::new(data.clone());
    for arg in &args[1..] {
        let Some((key, value)) = arg.split_once('=') else {
            fail(&format!("expected key=value, got '{arg}'"));
        };
        let number = || {
            value
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .unwrap_or_else(|| fail(&format!("'{key}' must be a positive whole number")))
        };
        let fraction = || {
            value
                .parse::<f32>()
                .ok()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .unwrap_or_else(|| fail(&format!("'{key}' must be a number")))
        };
        match key {
            "out" => settings.out = value.into(),
            "hidden" => settings.hidden = number(),
            "epochs" => settings.epochs = number(),
            "batch" => settings.batch = number(),
            "lr" => settings.learning_rate = fraction(),
            "result-weight" => settings.result_weight = fraction().min(1.0),
            "threads" => settings.threads = number(),
            "seed" => settings.seed = number() as u64,
            _ => fail(&format!("unknown setting '{key}'")),
        }
    }
    settings
}
