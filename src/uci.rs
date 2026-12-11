//! Universal Chess Interface front end.
//!
//! The UCI loop runs on the calling thread and each `go` runs the search on a
//! worker thread, so `stop` and `isready` are answered while the engine thinks.
//! The worker owns the `Searcher` for the duration of the search and hands it
//! back when joined.

use std::fmt::Display;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::board::Board;
use crate::eval::evaluate;
use crate::movegen::{legal_moves, perft, perft_unmake, try_move};
use crate::nnue::Network;
use crate::search::{Report, Searcher, MATE, MATE_BOUND};
use crate::strength::{Strength, MAX_ELO, MAX_LEVEL, MIN_ELO, MIN_LEVEL};
use crate::time::{Limits, MAX_MOVE_OVERHEAD_MS, MOVE_OVERHEAD_MS};

/// The network loaded on `uci` if it's there (see `set_eval_file`).
/// origin: guess — the name of our net files.
const DEFAULT_EVAL_FILE: &str = "sober.nnue";

/// `path` as given if it's a file, else (when relative) next to the engine.
fn find_file(path: &str) -> Option<String> {
    let given = std::path::Path::new(path);
    if given.is_file() {
        return Some(path.to_string());
    }
    if given.is_absolute() {
        return None;
    }
    let beside = std::env::current_exe().ok()?.parent()?.join(given);
    beside.is_file().then(|| beside.display().to_string())
}

const ENGINE_NAME: &str = concat!("SoberChess ", env!("CARGO_PKG_VERSION"));
const ENGINE_AUTHOR: &str = "Anirban Bose";

const DEFAULT_HASH_MB: usize = 64;
const MAX_HASH_MB: usize = 4096;
const SEARCH_THREAD_STACK: usize = 64 * 1024 * 1024;

/// Where UCI output goes: stdout in real use, a buffer in tests. Shared with the
/// search thread, which prints `info` and `bestmove`.
pub type Output = Arc<Mutex<dyn Write + Send>>;

fn send(out: &Output, line: impl Display) {
    let mut out = out.lock().expect("output lock poisoned");
    // If the GUI has gone away there is nobody left to tell.
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

/// The current game: the board plus the hashes of every earlier position, for
/// repetition detection.
struct Position {
    board: Board,
    history: Vec<u64>,
}

impl Position {
    fn start() -> Position {
        Position {
            board: Board::starting_position(),
            history: Vec::new(),
        }
    }

    /// `position [startpos | fen <fen>] [moves <m1> <m2> ...]`
    fn parse(args: &[&str]) -> Result<Position, String> {
        let moves_at = args.iter().position(|&t| t == "moves");
        let (setup, moves) = match moves_at {
            Some(i) => (&args[..i], &args[i + 1..]),
            None => (args, &[][..]),
        };

        let mut position = match setup.split_first() {
            Some((&"startpos", _)) => Position::start(),
            Some((&"fen", fen)) => Position {
                board: Board::from_fen(&fen.join(" "))?,
                history: Vec::new(),
            },
            _ => return Err("expected 'startpos' or 'fen'".into()),
        };

        for text in moves {
            let m = legal_moves(&position.board)
                .into_iter()
                .find(|m| m.to_string() == *text)
                .ok_or_else(|| format!("illegal move '{text}'"))?;
            position.history.push(position.board.hash);
            position.board.make_move(m);
        }
        Ok(position)
    }
}

struct Engine {
    position: Position,
    /// `None` while a search thread has it.
    searcher: Option<Searcher>,
    worker: Option<JoinHandle<Searcher>>,
    worker_is_infinite: bool,
    stop: Arc<AtomicBool>,
    out: Output,
    /// The three strength options. UCI_Elo only counts while UCI_LimitStrength
    /// is on; otherwise Skill Level decides.
    skill_level: u32,
    limit_strength: bool,
    elo: u32,
    move_overhead: u64,
    /// The loaded NNUE (`EvalFile`), or `None` for the hand-written evaluation.
    network: Option<Arc<Network>>,
    /// Whether `DEFAULT_EVAL_FILE` has been looked for (once, on `uci`).
    default_net_tried: bool,
}

impl Engine {
    fn new(out: Output) -> Engine {
        let stop = Arc::new(AtomicBool::new(false));
        Engine {
            position: Position::start(),
            searcher: Some(Searcher::new(DEFAULT_HASH_MB, stop.clone())),
            worker: None,
            worker_is_infinite: false,
            stop,
            out,
            skill_level: MAX_LEVEL,
            limit_strength: false,
            move_overhead: MOVE_OVERHEAD_MS,
            elo: MAX_ELO,
            network: None,
            default_net_tried: false,
        }
    }

    /// `EvalFile`: a network file, or empty for the hand-written evaluation.
    /// A relative path is looked for in the working directory, then next to
    /// the engine, so a `sober.nnue` beside the binary just works. The
    /// default file being missing is fine (hand-written evaluation); any other
    /// file that can't be loaded is an error, and the evaluation stays as it was.
    fn set_eval_file(&mut self, value: &str) {
        let network = match value {
            "" | "<empty>" => None,
            path => {
                match find_file(path).map(|p| (Network::load(&p), p)) {
                    Some((Ok(net), p)) => {
                        let hidden = net.hidden;
                        send(
                            &self.out,
                            format!(
                                "info string NNUE loaded: {p}, {hidden} hidden, {}",
                                net.simd().name()
                            ),
                        );
                        Some(Arc::new(net))
                    }
                    Some((Err(e), _)) => {
                        send(
                            &self.out,
                            format!("info string error: {e}; keeping the current evaluation"),
                        );
                        return;
                    }
                    None if path == DEFAULT_EVAL_FILE => None,
                    None => {
                        send(
                        &self.out,
                        format!("info string error: can't find {path}; keeping the current evaluation"),
                    );
                        return;
                    }
                }
            }
        };
        self.searcher().set_network(network.clone());
        self.network = network;
    }

    fn apply_strength(&mut self) {
        let strength = if self.limit_strength {
            Strength::from_elo(self.elo)
        } else {
            Strength::from_level(self.skill_level)
        };
        self.searcher().set_strength(strength);
    }

    /// Handles one line of input. Returns `false` on `quit`.
    fn handle(&mut self, line: &str) -> bool {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some((&command, args)) = tokens.split_first() else {
            return true;
        };

        match command {
            "uci" => {
                send(&self.out, format!("id name {ENGINE_NAME}"));
                send(&self.out, format!("id author {ENGINE_AUTHOR}"));
                send(
                    &self.out,
                    format!(
                        "option name Hash type spin default {DEFAULT_HASH_MB} min 1 max {MAX_HASH_MB}"
                    ),
                );
                send(
                    &self.out,
                    format!(
                        "option name Skill Level type spin default {MAX_LEVEL} min {MIN_LEVEL} max {MAX_LEVEL}"
                    ),
                );
                send(&self.out, "option name Clear Hash type button");
                send(
                    &self.out,
                    format!(
                        "option name Move Overhead type spin default {MOVE_OVERHEAD_MS} min 0 max {MAX_MOVE_OVERHEAD_MS}"
                    ),
                );
                send(
                    &self.out,
                    "option name UCI_LimitStrength type check default false",
                );
                send(
                    &self.out,
                    format!(
                        "option name UCI_Elo type spin default {MAX_ELO} min {MIN_ELO} max {MAX_ELO}"
                    ),
                );
                // A path: an NNUE file made by trainer/train.py. Empty: the
                // hand-written evaluation.
                send(
                    &self.out,
                    format!("option name EvalFile type string default {DEFAULT_EVAL_FILE}"),
                );
                // The default net, if it's there. Done on `uci`, which every
                // GUI sends first, so a later `setoption EvalFile` overrides it.
                if !self.default_net_tried {
                    self.default_net_tried = true;
                    self.set_eval_file(DEFAULT_EVAL_FILE);
                }
                send(&self.out, "uciok");
            }
            "isready" => send(&self.out, "readyok"),
            "setoption" => self.set_option(args),
            "ucinewgame" => {
                self.stop_search();
                self.searcher().new_game();
                self.position = Position::start();
            }
            "position" => {
                self.stop_search();
                match Position::parse(args) {
                    Ok(p) => self.position = p,
                    Err(e) => send(&self.out, format!("info string error: {e}")),
                }
            }
            "go" => {
                self.stop_search();
                match args {
                    ["perft", depth, ..] => self.perft_divide(depth, true),
                    ["perft-copy", depth, ..] => self.perft_divide(depth, false),
                    _ => self.start_search(Limits::parse(args)),
                }
            }
            "stop" => self.stop_search(),
            "ponderhit" | "debug" | "register" => {}
            "quit" => {
                self.stop_search();
                return false;
            }
            // Non-standard helpers for debugging and tuning.
            "d" => {
                let board = &self.position.board;
                send(&self.out, format!("{board}"));
                send(&self.out, format!("Fen: {}", board.to_fen()));
                send(&self.out, format!("Hash: {:016x}", board.hash));
            }
            "eval" => {
                let board = &self.position.board;
                let score = evaluate(board);
                send(&self.out, format!("Static eval (side to move): {score} cp"));
                if let Some(net) = &self.network {
                    let nnue = net.evaluate_board(board);
                    send(&self.out, format!("NNUE eval (side to move): {nnue} cp"));
                }
            }
            other => send(&self.out, format!("info string unknown command: {other}")),
        }
        true
    }

    /// Lets a running search finish on its own, unless it's `go infinite`.
    /// Used at end of input so scripted sessions get their `bestmove`.
    fn finish(&mut self) {
        if self.worker_is_infinite {
            self.stop_search();
        } else {
            self.join_worker();
        }
    }

    fn searcher(&mut self) -> &mut Searcher {
        self.searcher.as_mut().expect("no search running")
    }

    fn set_option(&mut self, args: &[&str]) {
        // setoption name <name> [value <value>]: buttons have no value.
        let Some(n) = args.iter().position(|&t| t == "name") else {
            return;
        };
        let value_at = args.iter().position(|&t| t == "value");
        let name = args[n + 1..value_at.unwrap_or(args.len())].join(" ");
        let value = value_at.map_or(String::new(), |v| args[v + 1..].join(" "));

        self.stop_search();
        match name.to_ascii_lowercase().as_str() {
            "hash" => match value.parse::<usize>() {
                Ok(mb) => self.searcher().set_hash_size(mb.clamp(1, MAX_HASH_MB)),
                Err(_) => send(&self.out, format!("info string error: bad Hash '{value}'")),
            },
            "skill level" => match value.parse::<u32>() {
                Ok(level) => {
                    self.skill_level = level;
                    self.apply_strength();
                }
                Err(_) => send(
                    &self.out,
                    format!("info string error: bad Skill Level '{value}'"),
                ),
            },
            "clear hash" => self.searcher().clear_hash(),
            "move overhead" => match value.parse::<u64>() {
                Ok(ms) => self.move_overhead = ms.min(MAX_MOVE_OVERHEAD_MS),
                Err(_) => send(
                    &self.out,
                    format!("info string error: bad Move Overhead '{value}'"),
                ),
            },
            "uci_limitstrength" => {
                self.limit_strength = value.eq_ignore_ascii_case("true");
                self.apply_strength();
            }
            "uci_elo" => match value.parse::<u32>() {
                Ok(elo) => {
                    self.elo = elo;
                    self.apply_strength();
                }
                Err(_) => send(
                    &self.out,
                    format!("info string error: bad UCI_Elo '{value}'"),
                ),
            },
            "evalfile" => self.set_eval_file(value.trim()),
            _ => send(&self.out, format!("info string unknown option: {name}")),
        }
    }

    fn start_search(&mut self, mut limits: Limits) {
        limits.move_overhead = Some(self.move_overhead);
        let mut searcher = self.searcher.take().expect("no search running");
        let board = self.position.board.clone();
        let history = self.position.history.clone();
        let out = self.out.clone();
        self.stop.store(false, Ordering::Relaxed);
        self.worker_is_infinite = limits.infinite;

        let worker = thread::Builder::new()
            .name("search".into())
            .stack_size(SEARCH_THREAD_STACK)
            .spawn(move || {
                let best = searcher.search(&board, &history, &limits, |r| send(&out, info_line(r)));
                match best {
                    Some(m) => send(&out, format!("bestmove {m}")),
                    // Checkmated or stalemated: UCI's null move.
                    None => send(&out, "bestmove 0000"),
                }
                searcher
            })
            .expect("failed to spawn search thread");
        self.worker = Some(worker);
    }

    fn stop_search(&mut self) {
        if self.worker.is_some() {
            self.stop.store(true, Ordering::Relaxed);
            self.join_worker();
        }
    }

    fn join_worker(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.searcher = Some(worker.join().expect("search thread panicked"));
            self.worker_is_infinite = false;
        }
    }

    /// Prints the node count under each root move, then the total (Stockfish
    /// style) and the time taken. `go perft` uses make/unmake on one board;
    /// `go perft-copy` copies the board for every move, to compare the two.
    fn perft_divide(&self, depth: &str, in_place: bool) {
        let Ok(depth) = depth.parse::<u32>() else {
            send(
                &self.out,
                format!("info string error: bad perft depth '{depth}'"),
            );
            return;
        };
        let board = &self.position.board;
        let start = std::time::Instant::now();
        let mut total = 0;
        if depth == 0 {
            total = 1;
        } else {
            for m in legal_moves(board) {
                let mut child = try_move(board, m).expect("legal move");
                let nodes = if in_place {
                    perft_unmake(&mut child, depth - 1)
                } else {
                    perft(&child, depth - 1)
                };
                send(&self.out, format!("{m}: {nodes}"));
                total += nodes;
            }
        }
        let millis = start.elapsed().as_millis() as u64;
        send(
            &self.out,
            format!(
                "info string perft {} ms, {} nodes/s",
                millis,
                total * 1000 / millis.max(1)
            ),
        );
        send(&self.out, format!("\nNodes searched: {total}"));
    }
}

fn info_line(report: &Report) -> String {
    let millis = report.elapsed.as_millis() as u64;
    let nps = report.nodes * 1000 / millis.max(1);
    let pv: Vec<String> = report.pv.iter().map(|m| m.to_string()).collect();
    format!(
        "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
        report.depth,
        report.seldepth,
        format_score(report.score),
        report.nodes,
        nps,
        report.hashfull,
        millis,
        pv.join(" ")
    )
}

/// `cp <n>` for normal scores, `mate <moves>` (negative if we are being mated).
fn format_score(score: i32) -> String {
    if score >= MATE_BOUND {
        format!("mate {}", (MATE - score + 1) / 2)
    } else if score <= -MATE_BOUND {
        format!("mate -{}", (MATE + score) / 2)
    } else {
        format!("cp {score}")
    }
}

/// Runs the UCI loop until `quit` or end of input.
pub fn run(input: impl BufRead, out: Output) -> io::Result<()> {
    let mut engine = Engine::new(out);
    for line in input.lines() {
        if !engine.handle(&line?) {
            return Ok(());
        }
    }
    engine.finish();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuffer {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn session(script: &str) -> String {
        let buffer = SharedBuffer::default();
        run(script.as_bytes(), Arc::new(Mutex::new(buffer.clone()))).unwrap();
        let bytes = buffer.0.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn eval_file_loads_a_network_and_searches_with_it() {
        let net = crate::nnue::tests::random_network(16, 9);
        let path = std::env::temp_dir().join(format!("sober-test-{}.nnue", std::process::id()));
        std::fs::write(&path, net.to_bytes()).unwrap();
        let out = session(&format!(
            "setoption name EvalFile value {}\nposition startpos\neval\ngo depth 4\n",
            path.display()
        ));
        std::fs::remove_file(&path).ok();
        assert!(out.contains("NNUE loaded"), "{out}");
        assert!(out.contains("NNUE eval (side to move)"), "{out}");
        assert_ne!(bestmove(&out), "0000");

        let bad = session("setoption name EvalFile value /no/such/file\n");
        assert!(bad.contains("info string error"), "{bad}");

        // The default name, missing: quietly the hand-written evaluation.
        let quiet = session("setoption name EvalFile value sober-test-missing-default.nnue\n");
        assert!(quiet.contains("can't find"), "{quiet}");
        assert!(session("uci\n").contains("option name EvalFile type string default sober.nnue"));
    }

    fn bestmove(output: &str) -> &str {
        output
            .lines()
            .find_map(|l| l.strip_prefix("bestmove "))
            .expect("no bestmove")
    }

    #[test]
    fn handshake() {
        let out = session("uci\nisready\n");
        assert!(out.starts_with("id name SoberChess"));
        assert!(out.contains("option name Hash type spin"));
        assert!(out.contains("uciok\n"));
        assert!(out.ends_with("readyok\n"));
    }

    #[test]
    fn go_depth_returns_legal_move() {
        let out = session("position startpos moves e2e4 e7e5\ngo depth 4\n");
        assert!(out.contains("info depth 4 "));
        let pos = Position::parse(&["startpos", "moves", "e2e4", "e7e5"]).unwrap();
        let best = bestmove(&out);
        assert!(legal_moves(&pos.board)
            .iter()
            .any(|m| m.to_string() == best));
    }

    #[test]
    fn finds_mate_and_reports_it() {
        let out = session("position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1\ngo depth 3\n");
        assert!(out.contains("score mate 1 "));
        assert_eq!(bestmove(&out), "a1a8");
    }

    #[test]
    fn checkmated_side_returns_null_move() {
        let out = session("position startpos moves f2f3 e7e5 g2g4 d8h4\ngo depth 3\n");
        assert_eq!(bestmove(&out), "0000");
    }

    #[test]
    fn stop_ends_infinite_search() {
        let out = session("position startpos\ngo infinite\nisready\nstop\n");
        assert!(out.contains("readyok"));
        bestmove(&out);
    }

    #[test]
    fn respects_movetime() {
        let start = std::time::Instant::now();
        let out = session("position startpos\ngo movetime 200\n");
        bestmove(&out);
        assert!(start.elapsed().as_millis() < 1_000);
    }

    #[test]
    fn illegal_move_is_rejected() {
        let out = session("position startpos moves e2e5\n");
        assert!(out.starts_with("info string error"));
    }

    #[test]
    fn perft_command() {
        for command in ["perft", "perft-copy"] {
            let out = session(&format!("position startpos\ngo {command} 3\n"));
            assert!(out.ends_with("Nodes searched: 8902\n"), "{command}: {out}");
        }
    }

    #[test]
    fn hash_option() {
        let out = session("setoption name Hash value 8\nisready\n");
        assert_eq!(out, "readyok\n");
    }

    #[test]
    fn clear_hash_button() {
        assert!(session("uci\n").contains("option name Clear Hash type button"));
        // A button has no value; after a search, clearing must be accepted
        // silently and the engine must still search.
        let out = session(
            "position startpos\ngo depth 3\nisready\nsetoption name Clear Hash\nisready\ngo depth 2\nisready\n",
        );
        assert!(
            !out.contains("unknown option") && !out.contains("error"),
            "{out}"
        );
        assert_eq!(out.matches("bestmove").count(), 2, "{out}");
    }

    #[test]
    fn strength_options() {
        let out = session("uci\n");
        assert!(out.contains("option name Skill Level type spin default 20 min 1 max 20"));
        assert!(out.contains("option name UCI_LimitStrength type check default false"));
        assert!(out.contains("option name Move Overhead type spin default 30 min 0 max 5000"));
        assert!(out.contains("option name UCI_Elo type spin"));

        // The weakest level still finishes depth 1 and plays a legal move,
        // and stops long before an unlimited depth-8 search would.
        let out = session("setoption name Skill Level value 1\nposition startpos\ngo depth 8\n");
        assert!(out.contains("info depth 1 "), "{out}");
        assert!(!out.contains("info depth 8 "), "{out}");
        let best = out
            .lines()
            .last()
            .unwrap()
            .strip_prefix("bestmove ")
            .unwrap();
        let board = Board::starting_position();
        assert!(legal_moves(&board).iter().any(|m| m.to_string() == best));

        let out = session(
            "setoption name UCI_LimitStrength value true\nsetoption name UCI_Elo value 1200\nisready\n",
        );
        assert_eq!(out, "readyok\n");
    }

    #[test]
    fn score_formatting() {
        assert_eq!(format_score(35), "cp 35");
        assert_eq!(format_score(MATE - 1), "mate 1");
        assert_eq!(format_score(MATE - 3), "mate 2");
        assert_eq!(format_score(-(MATE - 2)), "mate -1");
    }
}
