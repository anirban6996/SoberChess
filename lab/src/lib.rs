//! SoberChess Lab: the engine's own sources, compiled to WebAssembly with the
//! `sober_lab` hooks switched on, behind a tiny text-in / JSON-out API for
//! lab/www/index.html.
//!
//! JS writes a command into memory from `alloc`, calls `call(ptr, len)`, and
//! reads the JSON reply (`call`'s return value is its length) at `result_ptr()`.
//!
//! Commands:
//!   position startpos|fen <fen> [moves ...]   set the game
//!   move <uci> | undo | state                 play / take back / read the game
//!   eval [<fen>]                              traced static evaluation
//!   search <depth>                            traced iterative-deepening search
//!   children <node> | node <node>             explore the recorded tree
//!   perft <depth>                             move-generator check, divided

#![allow(dead_code)]

#[path = "../../src/bitboard.rs"]
mod bitboard;
#[path = "../../src/board.rs"]
mod board;
#[path = "../../src/eval.rs"]
mod eval;
#[path = "../../src/movegen.rs"]
mod movegen;
#[path = "../../src/moves.rs"]
mod moves;
#[path = "../../src/nnue.rs"]
mod nnue;
#[path = "../../src/piece.rs"]
mod piece;
#[path = "../../src/search.rs"]
mod search;
#[path = "../../src/strength.rs"]
mod strength;
#[path = "../../src/time.rs"]
mod time;
#[path = "../../src/tt.rs"]
mod tt;
#[path = "../../src/zobrist.rs"]
mod zobrist;

mod clock;
mod trace;

use std::cell::RefCell;
use std::fmt::Write;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use board::{square_name, Board};
use movegen::{captured_piece, in_check, legal_moves, perft, try_move};
use moves::{Move, MoveFlag};
use piece::{Color, PieceType};
use search::{Searcher, MATE, MATE_BOUND};
use time::Limits;
use trace::{EvalTrace, EVAL, NONE, TREE};

/// Same as the engine's UCI default, so node counts match `go depth N`.
const HASH_MB: usize = 64;

struct Game {
    /// Every position of the game so far; the last one is current.
    boards: Vec<Board>,
    played: Vec<String>,
    /// Where the recorded search tree starts, and the game before it.
    search_root: Board,
    search_history: Vec<u64>,
}

impl Game {
    fn new(board: Board) -> Game {
        Game {
            search_root: board.clone(),
            search_history: Vec::new(),
            boards: vec![board],
            played: Vec::new(),
        }
    }
    fn board(&self) -> &Board {
        self.boards.last().expect("at least one position")
    }
    fn history(&self) -> Vec<u64> {
        self.boards[..self.boards.len() - 1]
            .iter()
            .map(|b| b.hash)
            .collect()
    }
}

thread_local! {
    static GAME: RefCell<Game> = RefCell::new(Game::new(Board::starting_position()));
    static RESULT: RefCell<String> = const { RefCell::new(String::new()) };
}

// --- memory and dispatch ---------------------------------------------------

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// # Safety
/// `ptr` and `len` must come from one earlier `alloc`.
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len));
}

/// # Safety
/// `ptr..ptr+len` must be memory from `alloc` holding UTF-8.
#[no_mangle]
pub unsafe extern "C" fn call(ptr: *const u8, len: usize) -> usize {
    let bytes = std::slice::from_raw_parts(ptr, len);
    let reply = match std::str::from_utf8(bytes) {
        Ok(cmd) => dispatch(cmd).unwrap_or_else(|e| format!("{{\"error\":{}}}", q(&e))),
        Err(_) => "{\"error\":\"command is not UTF-8\"}".to_string(),
    };
    RESULT.with_borrow_mut(|r| *r = reply);
    RESULT.with_borrow(|r| r.len())
}

#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 {
    RESULT.with_borrow(|r| r.as_ptr())
}

fn dispatch(cmd: &str) -> Result<String, String> {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    let (&name, args) = tokens.split_first().ok_or("empty command")?;
    let num = |i: usize| -> Result<i64, String> {
        args.get(i)
            .and_then(|t| t.parse().ok())
            .ok_or(format!("{name}: expected a number"))
    };
    match name {
        "position" => set_position(args),
        "move" => play(args.first().ok_or("move: expected a move")?),
        "undo" => GAME.with_borrow_mut(|g| {
            if g.boards.len() > 1 {
                g.boards.pop();
                g.played.pop();
            }
            Ok(state_json(g))
        }),
        "state" => GAME.with_borrow(|g| Ok(state_json(g))),
        // `eval` traces the current position; `eval <fen>` any other one.
        "eval" if args.is_empty() => GAME.with_borrow(|g| Ok(eval_json(g.board()))),
        "eval" => Ok(eval_json(&Board::from_fen(&args.join(" "))?)),
        "search" => run_search(num(0)?.clamp(1, 12) as i32),
        "children" => children_json(num(0)? as u32),
        "node" => node_json(num(0)? as u32),
        "perft" => GAME.with_borrow(|g| Ok(perft_json(g.board(), num(0)?.clamp(0, 6) as u32))),
        other => Err(format!("unknown command '{other}'")),
    }
}

// --- game ------------------------------------------------------------------

fn set_position(args: &[&str]) -> Result<String, String> {
    let moves_at = args
        .iter()
        .position(|&t| t == "moves")
        .unwrap_or(args.len());
    let board = match args[..moves_at].split_first() {
        Some((&"startpos", _)) | None => Board::starting_position(),
        Some((&"fen", fen)) => Board::from_fen(&fen.join(" "))?,
        _ => return Err("expected 'startpos' or 'fen'".into()),
    };
    if board.king_square(Color::White).is_none() || board.king_square(Color::Black).is_none() {
        return Err("each side needs a king".into());
    }
    GAME.with_borrow_mut(|g| *g = Game::new(board));
    for m in args.iter().skip(moves_at + 1) {
        play(m)?;
    }
    GAME.with_borrow(|g| Ok(state_json(g)))
}

fn find_move(board: &Board, uci: &str) -> Option<Move> {
    legal_moves(board)
        .into_iter()
        .find(|m| m.to_string() == uci)
}

fn play(uci: &str) -> Result<String, String> {
    GAME.with_borrow_mut(|g| {
        let m = find_move(g.board(), uci).ok_or(format!("illegal move '{uci}'"))?;
        let san = san(g.board(), m);
        let next = try_move(g.board(), m).expect("legal");
        g.boards.push(next);
        g.played.push(san);
        Ok(state_json(g))
    })
}

fn status(board: &Board, history: &[u64]) -> &'static str {
    if legal_moves(board).is_empty() {
        return if in_check(board, board.side) {
            "checkmate"
        } else {
            "stalemate"
        };
    }
    if board.halfmove_clock >= 100 {
        return "draw by the 50-move rule";
    }
    if board.is_insufficient_material() {
        return "draw by insufficient material";
    }
    if history.iter().filter(|&&h| h == board.hash).count() >= 2 {
        return "draw by threefold repetition";
    }
    "playing"
}

/// Standard algebraic notation, with check and mate marks.
fn san(board: &Board, m: Move) -> String {
    let mut s = String::new();
    match m.flag {
        MoveFlag::KingsideCastle => s.push_str("O-O"),
        MoveFlag::QueensideCastle => s.push_str("O-O-O"),
        _ => {
            let piece = board.grid[m.from].expect("piece on from-square");
            let capture = captured_piece(board, m).is_some();
            if piece.kind == PieceType::Pawn {
                if capture {
                    s.push_str(&square_name(m.from)[..1]);
                }
            } else {
                s.push(piece.symbol().to_ascii_uppercase());
                let rivals: Vec<usize> = legal_moves(board)
                    .into_iter()
                    .filter(|o| {
                        o.to == m.to && o.from != m.from && board.grid[o.from] == Some(piece)
                    })
                    .map(|o| o.from)
                    .collect();
                if !rivals.is_empty() {
                    let from = square_name(m.from);
                    if rivals.iter().all(|&r| r % 8 != m.from % 8) {
                        s.push_str(&from[..1]);
                    } else if rivals.iter().all(|&r| r / 8 != m.from / 8) {
                        s.push_str(&from[1..]);
                    } else {
                        s.push_str(&from);
                    }
                }
            }
            if capture {
                s.push('x');
            }
            s.push_str(&square_name(m.to));
            if let MoveFlag::Promotion(kind) = m.flag {
                s.push('=');
                s.push(piece::Piece::new(kind, Color::White).symbol());
            }
        }
    }
    let child = try_move(board, m).expect("legal");
    if in_check(&child, child.side) {
        s.push(if legal_moves(&child).is_empty() {
            '#'
        } else {
            '+'
        });
    }
    s
}

fn state_json(g: &Game) -> String {
    let b = g.board();
    let history = g.history();
    let moves: Vec<String> = legal_moves(b)
        .into_iter()
        .map(|m| {
            format!(
                "{{\"uci\":{},\"san\":{},\"from\":{},\"to\":{}}}",
                q(&m.to_string()),
                q(&san(b, m)),
                m.from,
                m.to
            )
        })
        .collect();
    format!(
        "{{\"fen\":{},\"side\":{},\"hash\":\"{:016x}\",\"check\":{},\"status\":{},\"eval\":{},\"moves\":[{}],\"played\":[{}],\"start\":{}}}",
        q(&b.to_fen()),
        q(if b.side == Color::White { "w" } else { "b" }),
        b.hash,
        in_check(b, b.side),
        q(status(b, &history)),
        eval::evaluate(b),
        moves.join(","),
        g.played.iter().map(|s| q(s)).collect::<Vec<_>>().join(","),
        q(&g.boards[0].to_fen()),
    )
}

// --- evaluation ------------------------------------------------------------

fn eval_json(board: &Board) -> String {
    EVAL.with_borrow_mut(|e| *e = Some(EvalTrace::default()));
    let score = eval::evaluate(board);
    let t = EVAL.with_borrow_mut(|e| e.take()).expect("trace");
    let terms: Vec<String> = t
        .terms
        .iter()
        .map(|x| {
            format!(
                "{{\"name\":{},\"sq\":{},\"color\":{},\"mg\":{},\"eg\":{}}}",
                q(x.name),
                x.square.map_or(-1, |s| s as i64),
                q(if x.color == Color::White { "w" } else { "b" }),
                x.mg,
                x.eg
            )
        })
        .collect();
    format!(
        "{{\"score\":{score},\"side\":{},\"phase\":{},\"maxPhase\":24,\"mg\":{},\"eg\":{},\"blended\":{},\"mopUp\":{},\"terms\":[{}]}}",
        q(if board.side == Color::White { "w" } else { "b" }),
        t.phase,
        t.mg,
        t.eg,
        t.blended,
        t.after_mop_up.map_or("null".to_string(), |s| s.to_string()),
        terms.join(",")
    )
}

// --- search ----------------------------------------------------------------

fn run_search(depth: i32) -> Result<String, String> {
    let (board, history) = GAME.with_borrow_mut(|g| {
        g.search_root = g.board().clone();
        g.search_history = g.history();
        (g.search_root.clone(), g.search_history.clone())
    });
    TREE.with_borrow_mut(|t| {
        *t = trace::Tree::default();
        t.recording = true;
    });

    let mut searcher = Searcher::new(HASH_MB, Arc::new(AtomicBool::new(false)));
    let limits = Limits {
        depth: Some(depth),
        ..Limits::default()
    };
    let mut reports = Vec::new();
    let best = searcher.search(&board, &history, &limits, |r| {
        reports.push(format!(
            "{{\"depth\":{},\"seldepth\":{},\"score\":{},\"nodes\":{},\"ms\":{:.1},\"pv\":{}}}",
            r.depth,
            r.seldepth,
            r.score,
            r.nodes,
            r.elapsed.as_secs_f64() * 1000.0,
            line_json(&board, &r.pv)
        ));
    });
    TREE.with_borrow_mut(|t| t.recording = false);

    let iterations = TREE.with_borrow(|t| {
        t.iterations
            .iter()
            .filter(|i| i.root != NONE)
            .map(|i| {
                let size = t.nodes[i.root as usize].size;
                format!(
                    "{{\"depth\":{},\"root\":{},\"size\":{size}}}",
                    i.depth, i.root
                )
            })
            .collect::<Vec<_>>()
    });
    let (recorded, truncated) = TREE.with_borrow(|t| (t.nodes.len(), t.truncated));
    Ok(format!(
        "{{\"best\":{},\"mate\":{MATE},\"mateBound\":{MATE_BOUND},\"reports\":[{}],\"iterations\":[{}],\"recorded\":{recorded},\"truncated\":{truncated},\"limit\":{}}}",
        best.map_or("null".to_string(), |m| q(&m.to_string())),
        reports.join(","),
        iterations.join(","),
        trace::NODE_LIMIT
    ))
}

/// The moves from the search root down to `id`.
fn path_to(id: u32) -> Result<Vec<Move>, String> {
    TREE.with_borrow(|t| {
        let mut path = Vec::new();
        let mut at = id;
        if at as usize >= t.nodes.len() {
            return Err(format!("no node {id}"));
        }
        while at != NONE {
            let n = &t.nodes[at as usize];
            if let Some(m) = n.mv {
                path.push(m);
            }
            at = n.parent;
        }
        path.reverse();
        Ok(path)
    })
}

fn board_after(root: &Board, path: &[Move]) -> Board {
    path.iter().fold(root.clone(), |b, &m| {
        try_move(&b, m).expect("recorded move is legal")
    })
}

/// A line of moves as [{uci, san}], played from `board`.
fn line_json(board: &Board, line: &[Move]) -> String {
    let mut b = board.clone();
    let mut out = Vec::new();
    for &m in line {
        if !legal_moves(&b).contains(&m) {
            break;
        }
        out.push(format!(
            "{{\"uci\":{},\"san\":{}}}",
            q(&m.to_string()),
            q(&san(&b, m))
        ));
        b = try_move(&b, m).expect("legal");
    }
    format!("[{}]", out.join(","))
}

fn node_fields(n: &trace::Node, id: u32, parent_board: Option<&Board>) -> String {
    let (uci, san_text) = match (n.mv, parent_board) {
        (Some(m), Some(b)) => (m.to_string(), san(b, m)),
        _ => (String::new(), String::new()),
    };
    format!(
        "\"id\":{id},\"uci\":{},\"san\":{},\"order\":{},\"edge\":{},\"qs\":{},\"horizon\":{},\"ply\":{},\"depth\":{},\"alpha\":{},\"beta\":{},\"score\":{},\"note\":{},\"size\":{},\"done\":{},\"hasKids\":{}",
        q(&uci),
        q(&san_text),
        n.order,
        q(n.edge),
        n.qs,
        n.horizon,
        n.ply,
        n.depth,
        n.alpha,
        n.beta,
        n.score,
        q(n.note),
        n.size,
        n.done,
        n.first_child != NONE
    )
}

fn children_json(id: u32) -> Result<String, String> {
    let path = path_to(id)?;
    let board = GAME.with_borrow(|g| board_after(&g.search_root, &path));
    TREE.with_borrow(|t| {
        let mut out = Vec::new();
        let mut c = t.nodes[id as usize].first_child;
        while c != NONE {
            out.push(format!(
                "{{{}}}",
                node_fields(&t.nodes[c as usize], c, Some(&board))
            ));
            c = t.nodes[c as usize].next_sibling;
        }
        Ok(format!("[{}]", out.join(",")))
    })
}

fn node_json(id: u32) -> Result<String, String> {
    let path = path_to(id)?;
    let (root, board) =
        GAME.with_borrow(|g| (g.search_root.clone(), board_after(&g.search_root, &path)));
    let parent_board = (!path.is_empty()).then(|| board_after(&root, &path[..path.len() - 1]));
    TREE.with_borrow(|t| {
        let n = &t.nodes[id as usize];
        Ok(format!(
            "{{{},\"parent\":{},\"fen\":{},\"path\":{}}}",
            node_fields(n, id, parent_board.as_ref()),
            if n.parent == NONE {
                -1
            } else {
                n.parent as i64
            },
            q(&board.to_fen()),
            line_json(&root, &path)
        ))
    })
}

// --- perft -----------------------------------------------------------------

fn perft_json(board: &Board, depth: u32) -> String {
    let start = clock::Instant::now();
    let mut rows = Vec::new();
    let mut total = 0;
    if depth == 0 {
        total = 1;
    } else {
        for m in legal_moves(board) {
            let child = try_move(board, m).expect("legal");
            let n = perft(&child, depth - 1);
            total += n;
            rows.push(format!(
                "{{\"uci\":{},\"san\":{},\"nodes\":{n}}}",
                q(&m.to_string()),
                q(&san(board, m))
            ));
        }
    }
    format!(
        "{{\"depth\":{depth},\"total\":{total},\"ms\":{:.1},\"moves\":[{}]}}",
        start.elapsed().as_secs_f64() * 1000.0,
        rows.join(",")
    )
}

// --- json ------------------------------------------------------------------

fn q(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
