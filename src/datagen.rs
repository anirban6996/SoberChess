//! `sober-chess datagen`: plays games against itself and writes positions
//! labelled with the search score and the game's result. This is the training
//! data for Texel tuning and, later, the NNUE. Only our own games, no outside
//! data (see docs/ORIGINS.md).
//!
//! Each line of the output file is one position:
//!
//! ```text
//! <FEN> | <score> | <result>
//! ```
//!
//! `score` is the search score in centipawns and `result` the game's outcome
//! (1.0 win, 0.5 draw, 0.0 loss), both from White's point of view.
//!
//! Games run on several threads at once, each with its own `Searcher`. They
//! share nothing but a game counter (an atomic) and a channel to the thread
//! that writes the file, so the compiler can check there's no data race.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Instant;

use crate::board::Board;
use crate::movegen::{in_check, is_tactical, legal_moves};
use crate::nnue::Network;
use crate::piece::Color;
use crate::search::{Searcher, MATE_BOUND};
use crate::time::Limits;
use crate::zobrist::split_mix;

// ---------------------------------------------------------------------------
// Tuning parameters
// ---------------------------------------------------------------------------

/// Random moves played from the start position before the engine takes over,
/// so games don't all repeat the same opening.
/// origin: guess. Too few: games repeat; too many: silly positions.
const RANDOM_PLIES: usize = 8;

/// After the random moves, the opening is kept only if a short search scores it
/// within this many centipawns of equal; otherwise another is drawn. Random
/// moves often hand one side a big edge (White won 45% and Black 33% of
/// positions in the v1.1 data), which makes lopsided games and could bias a net.
/// origin: guess — one pawn.
const OPENING_MAX_SCORE: i32 = 100;

/// Give up on balance after this many tries and take the last opening, so a
/// game always starts.
/// origin: guess. Far more than needed in practice.
const OPENING_TRIES: usize = 1000;

/// A game still going after this many plies is scored as a draw.
/// origin: guess.
const MAX_PLIES: usize = 400;

/// Hash table size for each game thread.
/// origin: guess. Small, since each search is only a few thousand nodes.
const HASH_MB: usize = 16;

pub struct Settings {
    pub games: u64,
    pub out: String,
    /// Nodes searched per move.
    pub nodes: u64,
    pub threads: usize,
    pub seed: u64,
    /// An NNUE file to evaluate with (`None`: the hand-written evaluation).
    pub evalfile: Option<String>,
    /// The command line, for the notes file.
    pub command: String,
}

/// A position from one game, before the game's result is known.
struct Sample {
    fen: String,
    white_score: i32,
}

pub fn run(settings: &Settings) -> io::Result<()> {
    let network = match &settings.evalfile {
        Some(path) => Some(Arc::new(Network::load(path).map_err(io::Error::other)?)),
        None => None,
    };
    let notes_path = format!("{}.notes", settings.out);
    let mut notes = File::create(&notes_path)?;
    write!(notes, "{}", notes_header(settings, network.as_deref()))?;
    let mut out = BufWriter::new(File::create(&settings.out)?);
    let started = Instant::now();
    let next_game = Arc::new(AtomicU64::new(0));
    let (sender, receiver) = mpsc::channel::<Vec<String>>();

    let workers: Vec<_> = (0..settings.threads)
        .map(|thread_index| {
            let next_game = Arc::clone(&next_game);
            let sender = sender.clone();
            let (games, nodes) = (settings.games, settings.nodes);
            let mut rng = Rng::for_thread(settings.seed, thread_index as u64);
            let network = network.clone();
            thread::spawn(move || {
                let mut searcher = Searcher::new(HASH_MB, Arc::new(AtomicBool::new(false)));
                searcher.set_network(network);
                // Each game number is handed out once, whichever thread asks first.
                while next_game.fetch_add(1, Ordering::Relaxed) < games {
                    let lines = play_game(&mut searcher, &mut rng, nodes);
                    if sender.send(lines).is_err() {
                        break; // the writer has gone: nothing left to do
                    }
                }
            })
        })
        .collect();
    // The workers hold their own senders; dropping this one lets the loop
    // below end once they've all finished.
    drop(sender);

    let (mut games, mut positions) = (0u64, 0u64);
    for lines in receiver {
        for line in &lines {
            writeln!(out, "{line}")?;
        }
        games += 1;
        positions += lines.len() as u64;
        if games.is_multiple_of(100) || games == settings.games {
            let seconds = started.elapsed().as_secs_f64();
            eprintln!(
                "{games}/{} games, {positions} positions, {:.0} positions/s",
                settings.games,
                positions as f64 / seconds
            );
        }
    }
    for worker in workers {
        worker.join().expect("datagen thread panicked");
    }
    out.flush()?;
    writeln!(
        notes,
        "finished: {} UTC, {games} games, {positions} positions, {:.0} s",
        utc_now(),
        started.elapsed().as_secs_f64()
    )
}

/// The start of the notes file written next to the data: what made it, so a
/// data set's origin never has to be pieced together from logs afterwards.
fn notes_header(settings: &Settings, network: Option<&Network>) -> String {
    let evaluation = match (network, &settings.evalfile) {
        (Some(net), Some(path)) => format!("NNUE {path} ({} hidden)", net.hidden),
        _ => "hand-written".to_string(),
    };
    format!(
        "SoberChess datagen notes\n\
         command: {}\n\
         engine: {} {}, commit {}\n\
         started: {} UTC\n\
         games: {}, nodes a move: {}, threads: {}, seed: {}\n\
         random opening plies: {RANDOM_PLIES}, kept if within {OPENING_MAX_SCORE} cp of equal\n\
         max plies: {MAX_PLIES}, hash: {HASH_MB} MB a thread\n\
         evaluation: {evaluation}\n",
        settings.command,
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION"),
        env!("SOBER_COMMIT"),
        utc_now(),
        settings.games,
        settings.nodes,
        settings.threads,
        settings.seed,
    )
}

/// The current time as `YYYY-MM-DD HH:MM:SS`, in UTC.
fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (days, rest) = (secs / 86_400, secs % 86_400);
    let (y, m, d) = civil_from_days(days as i64);
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// Days since 1970-01-01 to (year, month, day) in the Gregorian calendar.
/// origin: algorithm — Howard Hinnant's `civil_from_days` (public domain).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// Plays one game and returns its output lines.
fn play_game(searcher: &mut Searcher, rng: &mut Rng, nodes: u64) -> Vec<String> {
    let limits = Limits {
        nodes: Some(nodes),
        ..Limits::default()
    };
    let (mut board, mut history) = balanced_opening(searcher, rng, &limits);
    searcher.new_game();

    let mut samples = Vec::new();
    let white_result = loop {
        let moves = legal_moves(&board);
        if moves.is_empty() {
            break if !in_check(&board, board.side) {
                0.5
            } else if board.side == Color::White {
                0.0
            } else {
                1.0
            };
        }
        let repetitions = history.iter().filter(|&&h| h == board.hash).count();
        if board.halfmove_clock >= 100
            || board.is_insufficient_material()
            || repetitions >= 2
            || history.len() >= MAX_PLIES
        {
            break 0.5;
        }

        let mut score = 0;
        let best = searcher
            .search(&board, &history, &limits, |report| score = report.score)
            .expect("there are legal moves");

        // Keep only quiet positions with a normal score: the evaluation can't
        // see a capture or a check coming, and a mate score isn't centipawns.
        if !in_check(&board, board.side) && !is_tactical(&board, best) && score.abs() < MATE_BOUND {
            let white_score = if board.side == Color::White {
                score
            } else {
                -score
            };
            samples.push(Sample {
                fen: board.to_fen(),
                white_score,
            });
        }
        history.push(board.hash);
        board.make_move(best);
    };

    samples
        .into_iter()
        .map(|s| format!("{} | {} | {:.1}", s.fen, s.white_score, white_result))
        .collect()
}

/// A random opening that a search with `limits` scores within
/// `OPENING_MAX_SCORE` of equal (see there).
fn balanced_opening(searcher: &mut Searcher, rng: &mut Rng, limits: &Limits) -> (Board, Vec<u64>) {
    let mut tries = 0;
    loop {
        let (board, history) = random_opening(rng);
        tries += 1;
        let mut score = 0;
        searcher.new_game();
        searcher.search(&board, &history, limits, |report| score = report.score);
        if score.abs() <= OPENING_MAX_SCORE || tries >= OPENING_TRIES {
            return (board, history);
        }
    }
}

/// Plays `RANDOM_PLIES` random legal moves from the start. Starts over if a
/// random game ends first.
fn random_opening(rng: &mut Rng) -> (Board, Vec<u64>) {
    'retry: loop {
        let mut board = Board::starting_position();
        let mut history = Vec::new();
        for _ in 0..RANDOM_PLIES {
            let moves = legal_moves(&board);
            if moves.is_empty() {
                continue 'retry;
            }
            let m = moves[rng.below(moves.len())];
            history.push(board.hash);
            board.make_move(m);
        }
        if legal_moves(&board).is_empty() {
            continue 'retry;
        }
        return (board, history);
    }
}

/// SplitMix64 as a random number generator (see zobrist.rs).
struct Rng(u64);

impl Rng {
    #[cfg(test)]
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    /// The generator for one worker thread. Each (seed, thread) pair gets its
    /// own stream: the seed is scrambled before the thread number goes in, so
    /// nearby seeds don't share streams. (`seed ^ (thread + 1)` did: seed 1's
    /// thread 2 equals seed 3's thread 0, which duplicated whole games across
    /// data files.)
    fn for_thread(seed: u64, thread: u64) -> Rng {
        let (_, scrambled) = split_mix(seed);
        let (_, state) = split_mix(scrambled ^ thread);
        Rng(state)
    }

    /// A number in `0..n`. The tiny bias of `%` doesn't matter for picking moves.
    fn below(&mut self, n: usize) -> usize {
        let (state, value) = split_mix(self.0);
        self.0 = state;
        (value % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_become_calendar_dates() {
        // Reference day counts from Python's datetime.
        for (days, date) in [
            (0, (1970, 1, 1)),
            (11_016, (2000, 2, 29)),
            (19_723, (2024, 1, 1)),
            (20_798, (2026, 12, 11)),
            (47_541, (2100, 3, 1)),
        ] {
            assert_eq!(civil_from_days(days), date, "{days}");
        }
    }

    #[test]
    fn game_lines_are_well_formed() {
        let mut searcher = Searcher::new(1, Arc::new(AtomicBool::new(false)));
        let mut rng = Rng::new(42);
        let lines = play_game(&mut searcher, &mut rng, 500);
        assert!(!lines.is_empty());

        let mut results = Vec::new();
        for line in &lines {
            let parts: Vec<&str> = line.split(" | ").collect();
            assert_eq!(parts.len(), 3, "{line}");
            let board = Board::from_fen(parts[0]).expect("valid FEN");
            assert!(!in_check(&board, board.side), "{line}");
            parts[1].parse::<i32>().expect("score is an integer");
            results.push(parts[2]);
        }
        // Every position of a game carries the same result.
        assert!(results.iter().all(|r| *r == results[0]));
        assert!(["1.0", "0.5", "0.0"].contains(&results[0]));
    }

    #[test]
    fn nearby_seeds_share_no_thread_streams() {
        let mut seen = std::collections::HashSet::new();
        for seed in 0..64 {
            for thread in 0..64 {
                assert!(
                    seen.insert(Rng::for_thread(seed, thread).0),
                    "seed {seed} thread {thread}"
                );
            }
        }
    }

    #[test]
    fn openings_differ_by_seed() {
        let (a, _) = random_opening(&mut Rng::new(1));
        let (b, _) = random_opening(&mut Rng::new(2));
        assert_ne!(a.to_fen(), b.to_fen());
    }
}
