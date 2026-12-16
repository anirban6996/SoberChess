//! Iterative-deepening alpha-beta search.
//!
//! Layout of a search:
//! - `search` runs `negamax` at depth 1, 2, 3, ... until time, depth or nodes
//!   run out, reporting each finished iteration.
//! - `negamax` is principal-variation search (PVS) with a transposition table,
//!   check extension, mate-distance pruning and draw detection.
//! - `quiescence` resolves captures at the leaves so the evaluation is never
//!   taken in the middle of an exchange.
//! - Moves are ordered: TT move, captures (MVV-LVA), queen promotions,
//!   killer moves, then quiet moves by history score: how often the move
//!   caused a cutoff, in general and as a reply to the move just before it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use crate::board::Board;
use crate::eval::evaluate;
use crate::movegen::{
    captured_piece, generate_pseudo_legal_moves, in_check, is_tactical, legal_moves, see,
};
use crate::moves::{Move, MoveFlag, MAX_MOVES};
use crate::nnue::Network;
use crate::piece::Piece;
use crate::piece::{Color, PieceType};
use crate::strength::Strength;
use crate::time::{self, Limits, TimeBudget};
use crate::tt::{Bound, Entry, TranspositionTable};

// ---------------------------------------------------------------------------
// Tuning parameters
// ---------------------------------------------------------------------------

/// Move ordering priorities. Higher is searched first.
/// origin: derived — only their order matters; the gaps leave room for the
/// MVV-LVA and history scores added on top.
const ORDER_TT_MOVE: i32 = 1_000_000;
const ORDER_CAPTURE: i32 = 100_000;
const ORDER_QUEEN_PROMOTION: i32 = 90_000;
const ORDER_KILLERS: [i32; 2] = [80_000, 79_000];
const ORDER_UNDER_PROMOTION: i32 = -100_000;

/// Piece values used only for MVV-LVA capture ordering (most valuable victim
/// first, least valuable attacker as tie-break). Indexed by `PieceType::index()`.
/// origin: copied — same values as MATERIAL_MG in eval.rs (see there).
const ORDER_PIECE_VALUE: [i32; 6] = [100, 320, 330, 500, 950, 0];
/// Piece values for static exchange evaluation: the ordering values, with
/// the king worth more than everything else together so it's never traded.
/// origin: derived — from ORDER_PIECE_VALUE.
const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 950, 100_000];
/// Captures that lose material by SEE are tried after every quiet move.
/// origin: derived — below any history score: at worst
/// -(HISTORY_LIMIT + REPLY_HISTORY_LIMIT) = -78,000, while a losing capture
/// gets at most -100,000 + 10 × 950.
const ORDER_LOSING_CAPTURE: i32 = -100_000;

/// History scores approach this (or minus this) and never pass it (see
/// `nudge`), keeping them below the killer-move priority.
/// origin: derived — must stay below ORDER_KILLERS (79,000).
const HISTORY_LIMIT: i32 = 50_000;

/// Reply-history scores approach this and never pass it (see `nudge`).
/// origin: derived — added to a history score (at most HISTORY_LIMIT), the sum
/// must stay below ORDER_KILLERS (79,000), and it must fit in an `i16`.
const REPLY_HISTORY_LIMIT: i32 = 28_000;
/// Rows of the reply table: the previous move as (piece with colour, to).
/// origin: derived — 12 pieces × 64 squares.
const PREVIOUS_MOVES: usize = 12 * 64;
/// Columns: the reply as (piece, to). Its colour is always the opposite of the
/// previous move's, so it needs no index of its own.
/// origin: derived — 6 pieces × 64 squares.
const REPLIES: usize = 6 * 64;
/// When a quiet move causes a cutoff, at most this many quiet moves tried
/// before it are marked down.
/// origin: guess — cutoffs this late are rare, and it keeps the list small.
const MAX_FAILED_QUIETS: usize = 32;

/// How often (in nodes) to check the clock and the stop flag.
/// origin: guess — a common choice; a power of two so the check is a mask.
const CHECK_INTERVAL: u64 = 2048;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// origin: guess (MAX_PLY). INFINITY and MATE: guess — chosen far above any
// real evaluation, with room below MATE for MAX_PLY mate distances.
/// Null-move pruning: how many plies shallower the search after a null move
/// is than a normal reply would be, near the leaves.
/// origin: copied — R = 2, the reduction Donninger recommended ("Null Move and
/// Deep Search", ICCA Journal, 1993). To be tuned by SPRT.
const NULL_MOVE_REDUCTION: i32 = 2;
/// One more ply for every this many plies of depth: the deeper the search, the
/// more a free move that still doesn't help the opponent says.
/// origin: guess. To be tuned by SPRT.
const NULL_MOVE_DEPTH_DIVISOR: i32 = 4;
/// Only try a null move when the reduced search still reaches depth 0 or more
/// (`depth - 1 - R >= 0`); below that it would only be a quiescence search.
/// origin: derived — from NULL_MOVE_REDUCTION. (Deeper, the extra reduction
/// grows more slowly than the depth, so it stays at 0 or more.)
const NULL_MOVE_MIN_DEPTH: i32 = NULL_MOVE_REDUCTION + 1;

/// Reverse futility pruning: at depth `d`, a node whose static evaluation is
/// at least `d × RFP_MARGIN` above beta is assumed to stay above it.
/// origin: guess — about a pawn per remaining ply. To be tuned by SPRT.
const RFP_MARGIN: i32 = 100;
/// Only this close to the leaves: deeper, the margin stops being a safe bet.
/// origin: guess. To be tuned by SPRT.
const RFP_MAX_DEPTH: i32 = 6;

/// Futility pruning: at depth `d`, a quiet move is skipped when the static
/// evaluation plus `d × FUTILITY_MARGIN` is still no better than alpha.
/// origin: guess — a bit more than a pawn per remaining ply. To be tuned by SPRT.
const FUTILITY_MARGIN: i32 = 150;
/// origin: guess. To be tuned by SPRT.
const FUTILITY_MAX_DEPTH: i32 = 3;

/// Late move pruning: at depth `d`, after `d × LMP_QUIETS_PER_DEPTH` quiet
/// moves have been tried, the remaining quiet moves are skipped.
/// origin: guess — linear in depth. To be tuned by SPRT.
const LMP_QUIETS_PER_DEPTH: usize = 6;
/// origin: guess. To be tuned by SPRT.
const LMP_MAX_DEPTH: i32 = 3;

/// Aspiration windows: from this depth on, each iteration starts with a
/// window this wide on either side of the previous iteration's score.
/// origin: guess. To be tuned by SPRT.
const ASPIRATION_WINDOW: i32 = 25;
/// Shallow iterations are cheap and their scores jump around, so they use
/// the full window.
/// origin: guess.
const ASPIRATION_MIN_DEPTH: i32 = 4;

/// Late move reductions: moves this far down the ordered list are searched
/// shallower first. Moves before it (the hash move, captures, killers and the
/// best-scoring quiet moves) always get the full depth.
/// origin: guess. To be tuned by SPRT.
const LMR_FULL_DEPTH_MOVES: usize = 3;
/// How many plies shallower a late move is searched at first: at least 1, and
/// `ln(depth) × ln(move number) / LMR_DIVISOR`. The logarithms make it grow
/// with both, but ever more slowly: the 40th move isn't twice as hopeless as
/// the 20th.
/// origin: algorithm (the log × log shape is a widely used one); guess (the
/// divisor, which gives 2 plies at depth 6, move 10). To be tuned by SPRT.
const LMR_DIVISOR: f64 = 2.0;
/// Depths and move numbers from here on share the table's last entry.
/// origin: guess — logarithms barely grow past it.
const LMR_TABLE_SIZE: usize = 64;
/// Only reduce when the reduced search still has a ply of its own left, even
/// with the smallest reduction: `depth - 1 - 1 >= 1`.
/// origin: derived.
const LMR_MIN_DEPTH: i32 = 3;

/// Singular extension: from this depth on, check whether the hash move is the
/// only good one, and if so search it one ply deeper.
/// origin: guess — the check costs a search of its own, so only where the
/// subtree is big enough to pay for it. To be tuned by SPRT.
const SINGULAR_MIN_DEPTH: i32 = 8;
/// The hash entry's search may be at most this much shallower than ours.
/// origin: guess. To be tuned by SPRT.
const SINGULAR_MAX_DEPTH_GAP: i32 = 3;
/// "The only good one": every other move scores at least this many centipawns
/// per ply of depth worse.
/// origin: guess. To be tuned by SPRT.
const SINGULAR_MARGIN: i32 = 2;

pub const MAX_PLY: usize = 128;
pub const INFINITY: i32 = 32_000;
/// Score for delivering mate right now; mate in N plies scores `MATE - N`.
pub const MATE: i32 = 31_000;
/// Any score beyond this is a forced mate.
pub const MATE_BOUND: i32 = MATE - MAX_PLY as i32;

/// Sent after each completed iteration, for UCI `info` lines.
pub struct Report {
    pub depth: i32,
    pub seldepth: usize,
    pub score: i32,
    pub nodes: u64,
    pub elapsed: Duration,
    pub hashfull: usize,
    pub pv: Vec<Move>,
}

pub struct Searcher {
    /// Shared with the other search threads, if any (see tt.rs).
    tt: Arc<TranspositionTable>,
    /// Two quiet moves per ply that recently caused a beta cutoff.
    killers: [[Option<Move>; 2]; MAX_PLY],
    /// `null_moves[ply]`: the move made at `ply` on the current line is a null
    /// move. Stops two null moves in a row.
    null_moves: [bool; MAX_PLY],
    /// How well quiet moves have done, indexed `[from][to]`: up for causing a
    /// cutoff, down for being tried before the move that did.
    history: Box<[[i32; 64]; 64]>,
    /// The same, but for a quiet move as a reply to the move before it:
    /// `[previous move][reply]` (see PREVIOUS_MOVES and REPLIES).
    reply_history: Vec<[i16; REPLIES]>,
    /// `excluded[ply]`: the move left out of the search at `ply`, to see how
    /// good the others are (see SINGULAR_MIN_DEPTH).
    excluded: [Option<Move>; MAX_PLY],
    /// `static_evals[ply]`: the static evaluation at `ply` on the current line,
    /// `None` when in check there.
    static_evals: [Option<i32>; MAX_PLY],
    /// Late move reductions, `[depth][move number]` (see LMR_DIVISOR).
    reductions: Box<[[u8; LMR_TABLE_SIZE]; LMR_TABLE_SIZE]>,
    /// `played[ply]`: the move made at `ply` on the current line, as a row of
    /// `reply_history`. `None` for a null move, which has no piece.
    played: [Option<usize>; MAX_PLY],
    /// Triangular principal-variation table: `pv[ply]` is the best line from `ply`.
    pv: Vec<Vec<Move>>,
    /// Hashes of every position from the game start up to the current node's
    /// parent, for repetition detection.
    path: Vec<u64>,
    /// `go searchmoves`: the only root moves to search (empty: all).
    root_filter: Vec<Move>,
    nodes: u64,
    seldepth: usize,
    /// The current iteration's depth.
    root_depth: i32,
    /// Set from outside (the UCI thread) to abort the search.
    stop_signal: Arc<AtomicBool>,
    stopped: bool,
    /// True during the depth-1 iteration: the clock and `stop` are ignored
    /// until it finishes, so the move played always comes from a search.
    finishing_depth_one: bool,
    start: Instant,
    budget: TimeBudget,
    node_limit: Option<u64>,
    /// Handicap for playing weaker on purpose (see strength.rs).
    strength: Strength,
    /// Changes every game so a weakened engine makes different mistakes.
    noise_seed: u64,
    /// With several search threads: nodes searched by the helper threads,
    /// which they add to as they go and the main thread includes in its
    /// reports. `None` when searching alone.
    helper_nodes: Option<Arc<AtomicU64>>,
    /// True for a helper thread: it adds its nodes to `helper_nodes`.
    is_helper: bool,
    /// How many of `nodes` a helper has already added to `helper_nodes`.
    published_nodes: u64,
    /// The NNUE evaluation, if one is loaded; otherwise the hand-written one.
    nnue: Option<Arc<Network>>,
    /// NNUE accumulators, one pair per ply (`2 * hidden` values each): ply
    /// `p`'s are updated from ply `p - 1`'s as moves are made.
    accumulators: Vec<i16>,
}

impl Searcher {
    pub fn new(hash_megabytes: usize, stop_signal: Arc<AtomicBool>) -> Searcher {
        Searcher::with_table(
            Arc::new(TranspositionTable::new(hash_megabytes)),
            stop_signal,
        )
    }

    /// A searcher using an existing table, so several threads can share one.
    pub fn with_table(tt: Arc<TranspositionTable>, stop_signal: Arc<AtomicBool>) -> Searcher {
        Searcher {
            tt,
            killers: [[None; 2]; MAX_PLY],
            null_moves: [false; MAX_PLY],
            history: Box::new([[0; 64]; 64]),
            reply_history: vec![[0; REPLIES]; PREVIOUS_MOVES],
            excluded: [None; MAX_PLY],
            static_evals: [None; MAX_PLY],
            reductions: Box::new(reduction_table()),
            played: [None; MAX_PLY],
            pv: (0..=MAX_PLY).map(|_| Vec::with_capacity(MAX_PLY)).collect(),
            path: Vec::new(),
            root_filter: Vec::new(),
            nodes: 0,
            seldepth: 0,
            root_depth: 0,
            stop_signal,
            stopped: false,
            finishing_depth_one: false,
            start: Instant::now(),
            budget: TimeBudget::UNLIMITED,
            node_limit: None,
            strength: Strength::FULL,
            noise_seed: random_seed(),
            helper_nodes: None,
            is_helper: false,
            published_nodes: 0,
            nnue: None,
            accumulators: Vec::new(),
        }
    }

    /// Joins a group of search threads sharing `helper_nodes`: the main thread
    /// reports the group's total, helpers add their nodes to it.
    pub fn join_group(&mut self, helper_nodes: Arc<AtomicU64>, is_helper: bool) {
        self.helper_nodes = Some(helper_nodes);
        self.is_helper = is_helper;
    }

    /// Nodes to report: this thread's, plus the helpers' when this is the main
    /// thread of a group.
    fn reported_nodes(&self) -> u64 {
        match &self.helper_nodes {
            Some(counter) if !self.is_helper => self.nodes + counter.load(Ordering::Relaxed),
            _ => self.nodes,
        }
    }

    fn publish_nodes(&mut self) {
        if let (true, Some(counter)) = (self.is_helper, &self.helper_nodes) {
            counter.fetch_add(self.nodes - self.published_nodes, Ordering::Relaxed);
            self.published_nodes = self.nodes;
        }
    }

    pub fn set_strength(&mut self, strength: Strength) {
        self.strength = strength;
    }

    /// The static evaluation, plus the strength handicap's noise (zero at full
    /// strength).
    fn evaluate(&self, board: &Board, ply: usize) -> i32 {
        let score = match &self.nnue {
            Some(net) => {
                let width = 2 * net.hidden;
                let acc = &self.accumulators[ply * width..][..width];
                let score = net.evaluate(acc, board.side, board.occupied().count_ones());
                // The incrementally updated accumulators must match a fresh sum.
                debug_assert_eq!(score, net.evaluate_board(board), "{}", board.to_fen());
                // A net's output has no built-in limit; keep it below the
                // mate scores so the search never reads it as a forced mate.
                score.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
            }
            None => evaluate(board),
        };
        score + self.strength.noise(board.hash, self.noise_seed)
    }

    /// Uses `net` as the evaluation, or the hand-written one with `None`.
    /// Clears the hash table: its scores came from the old evaluation.
    pub fn set_network(&mut self, net: Option<Arc<Network>>) {
        self.tt.clear();
        self.accumulators = match &net {
            Some(n) => vec![0; (MAX_PLY + 1) * 2 * n.hidden],
            None => Vec::new(),
        };
        self.nnue = net;
    }

    /// Ply `ply + 1`'s accumulators, from ply `ply`'s: `parent` is the squares
    /// before the move just made on `child`. Does nothing without a network.
    fn update_accumulators(&mut self, parent: &[Option<Piece>; 64], child: &Board, ply: usize) {
        if let Some(net) = &self.nnue {
            let width = 2 * net.hidden;
            let (before, after) = self.accumulators.split_at_mut((ply + 1) * width);
            net.update(parent, &before[ply * width..], child, &mut after[..width]);
        }
    }

    pub fn set_hash_size(&mut self, megabytes: usize) {
        self.tt = Arc::new(TranspositionTable::new(megabytes));
    }

    /// The table, to share it with another searcher.
    pub fn table(&self) -> Arc<TranspositionTable> {
        Arc::clone(&self.tt)
    }

    pub fn set_table(&mut self, tt: Arc<TranspositionTable>) {
        self.tt = tt;
    }

    /// Empty the transposition table (UCI `Clear Hash`), keeping the rest.
    pub fn clear_hash(&mut self) {
        self.tt.clear();
    }

    /// Forget everything learned from the previous game.
    pub fn new_game(&mut self) {
        self.tt.clear();
        self.forget_game();
    }

    /// Like `new_game`, but leaves the (possibly shared) table alone: for
    /// helper threads, whose table the main thread clears once for all.
    pub fn forget_game(&mut self) {
        *self.history = [[0; 64]; 64];
        self.reply_history.fill([0; REPLIES]);
        self.killers = [[None; 2]; MAX_PLY];
        self.noise_seed = random_seed();
    }

    /// Searches `board` and returns the best move, or `None` if there are no legal
    /// moves. `game_history` holds the hashes of earlier positions in the game.
    pub fn search(
        &mut self,
        board: &Board,
        game_history: &[u64],
        limits: &Limits,
        mut on_iteration: impl FnMut(&Report),
    ) -> Option<Move> {
        self.start = Instant::now();
        self.budget = time::plan(limits, board.side);
        // The strength handicap's node cap starts at depth 2 (below), so even
        // the weakest level finishes one full iteration and picks a real move.
        self.node_limit = limits.nodes;
        let handicap_limit = match (limits.nodes, self.strength.node_limit()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.nodes = 0;
        self.published_nodes = 0;
        self.stopped = false;
        self.killers = [[None; 2]; MAX_PLY];
        self.age_history();
        for score in self.reply_history.iter_mut().flatten() {
            *score /= 2;
        }
        self.path.clear();
        self.path.extend_from_slice(game_history);

        // The search plays moves on this one board and takes them back
        // (make/unmake), so it works on its own copy.
        let mut board = board.clone();
        let board = &mut board;
        if let Some(net) = &self.nnue {
            net.refresh(board, &mut self.accumulators[..2 * net.hidden]);
        }
        let mut root_moves = legal_moves(board);
        // `go searchmoves`: keep only the listed moves. A list with no legal
        // move in it is ignored, so there's always something to play.
        self.root_filter.clear();
        if !limits.searchmoves.is_empty() {
            let wanted: Vec<Move> = root_moves
                .iter()
                .copied()
                .filter(|m| limits.searchmoves.contains(&m.to_string()))
                .collect();
            if !wanted.is_empty() {
                root_moves = wanted.clone();
                self.root_filter = wanted;
            }
        }
        let mut best_move = *root_moves.first()?;
        // `go mate N`: a mate in N moves is at most 2N - 1 plies away.
        let mate_depth = limits.mate.map(|n| (2 * n as i32).min(MAX_PLY as i32 - 1));
        let max_depth = limits
            .depth
            .or(mate_depth)
            .unwrap_or(MAX_PLY as i32 - 1)
            .clamp(1, MAX_PLY as i32 - 1);

        // Nodes searched by the first iteration, to measure how fast iterations
        // grow and so predict how long the next one will take.
        let mut first_nodes = 0;
        let mut previous_score: i32 = 0;
        for depth in 1..=max_depth {
            // Depth 1 is cheap (well under a millisecond), so finish it even
            // if `stop` or the clock says otherwise; then the move played is
            // never just the first legal one.
            self.finishing_depth_one = depth == 1;
            if depth == 2 {
                self.node_limit = handicap_limit;
            }
            let iteration_start = self.start.elapsed();
            let nodes_before = self.nodes;
            self.seldepth = 0;
            self.root_depth = depth;
            // Aspiration window: search a narrow window around the last score.
            // If the score falls outside it, widen that side and search again,
            // twice as wide each time.
            let mut delta = ASPIRATION_WINDOW;
            let (mut alpha, mut beta) =
                if depth >= ASPIRATION_MIN_DEPTH && previous_score.abs() < MATE_BOUND {
                    (previous_score - delta, previous_score + delta)
                } else {
                    (-INFINITY, INFINITY)
                };
            let score = loop {
                let score = self.negamax(board, depth, alpha, beta, 0);
                if self.stopped {
                    break score;
                }
                if score <= alpha {
                    alpha = (alpha - delta).max(-INFINITY);
                } else if score >= beta {
                    beta = (beta + delta).min(INFINITY);
                } else {
                    break score;
                }
                delta *= 2;
            };

            // An interrupted iteration still searched the previous best move first,
            // so any move it settled on is at least as good.
            if let Some(&m) = self.pv[0].first() {
                best_move = m;
            }
            if self.stopped {
                break;
            }

            previous_score = score;
            on_iteration(&Report {
                depth,
                seldepth: self.seldepth,
                score,
                nodes: self.reported_nodes(),
                elapsed: self.start.elapsed(),
                hashfull: self.tt.hashfull(),
                pv: self.pv[0].clone(),
            });

            let elapsed = self.start.elapsed();
            let iteration_nodes = self.nodes - nodes_before;
            if depth == 1 {
                first_nodes = iteration_nodes;
            }
            let growth = time::iteration_growth(first_nodes, iteration_nodes, depth as u32 - 1);
            let out_of_time = self.budget.soft.is_some_and(|soft| {
                elapsed >= soft
                    || (self.budget.predict
                        && depth > 1
                        && !time::next_iteration_fits(
                            soft,
                            elapsed,
                            elapsed - iteration_start,
                            growth,
                        ))
            });
            let only_move = root_moves.len() == 1 && self.budget.soft.is_some();
            let mate_found = score.abs() >= MATE_BOUND && depth >= MATE - score.abs();
            if out_of_time || only_move || (mate_found && !limits.infinite) {
                break;
            }
        }

        // UCI: under `go infinite`, don't answer until the GUI sends `stop`.
        if limits.infinite {
            while !self.stop_signal.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        Some(best_move)
    }

    /// The main search: alpha-beta (negamax form) with a principal-variation
    /// window, to `depth` plies, then quiescence.
    fn negamax(
        &mut self,
        board: &mut Board,
        depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
    ) -> i32 {
        self.pv[ply].clear();
        if self.should_stop() {
            return 0;
        }
        #[cfg(debug_assertions)]
        board.assert_consistent();
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);

        let is_root = ply == 0;
        if !is_root {
            if self.is_draw(board) {
                return 0;
            }
            // Mate-distance pruning: no line from here can beat a mate already found
            // closer to the root.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(board, ply);
        }

        let in_check = in_check(board, board.side);
        // Check extension: never stop searching while in check.
        let depth = if in_check { depth + 1 } else { depth };
        if depth <= 0 {
            return self.quiescence(board, alpha, beta, ply);
        }

        // With a move left out this isn't the position the table knows, so
        // neither read its result nor store ours.
        let excluded = self.excluded[ply];
        let tt_entry = self.tt.probe(board.hash).filter(|_| excluded.is_none());
        let tt_move = tt_entry.and_then(|e| e.best_move);
        if let Some(entry) = tt_entry.filter(|_| !is_root) {
            if let Some(score) = usable_score(&entry, depth, alpha, beta, ply) {
                return score;
            }
        }

        // Zero-window nodes only need to know "above beta or not", so they can
        // take the shortcuts below; full-window nodes need an exact score.
        let zero_window = beta - alpha == 1;
        // The static evaluation, for the pruning decisions. Not computed in
        // check, where the position is too sharp for it to mean much.
        let static_eval = if in_check {
            -INFINITY
        } else {
            self.evaluate(board, ply)
        };
        self.static_evals[ply] = (!in_check).then_some(static_eval);
        // Whether our position got better since our last move. If so, a score
        // above beta is easier to believe; if not, late moves are less likely
        // to save us.
        let improving = !in_check
            && ply >= 2
            && self.static_evals[ply - 2].is_some_and(|before| static_eval > before);

        // Reverse futility pruning: near the leaves, if we're so far above beta
        // that even losing a margin per remaining ply keeps us there, stop.
        // One margin less when improving.
        if zero_window
            && !in_check
            && depth <= RFP_MAX_DEPTH
            && beta.abs() < MATE_BOUND
            && static_eval - RFP_MARGIN * (depth - i32::from(improving)) >= beta
        {
            return static_eval;
        }

        // Null-move pruning: let the opponent move twice in a row. If we're still
        // above beta after a shallower search, a real move would almost surely
        // be too, so skip this node. Not when in check (passing would be
        // illegal), not right after another null move, and not with only pawns
        // left, where being forced to move can be the problem (zugzwang).
        if zero_window
            && !in_check
            && excluded.is_none()
            && depth >= NULL_MOVE_MIN_DEPTH
            && !self.null_move_at(ply.wrapping_sub(1))
            && beta.abs() < MATE_BOUND
            && has_pieces(board, board.side)
            && static_eval >= beta
        {
            self.path.push(board.hash);
            let undo = board.make_null();
            let squares = board.grid; // a null move moves no piece
            self.update_accumulators(&squares, board, ply);
            self.null_moves[ply] = true;
            self.played[ply] = None;
            let score = -self.negamax(
                board,
                depth - 1 - NULL_MOVE_REDUCTION - depth / NULL_MOVE_DEPTH_DIVISOR,
                -beta,
                -beta + 1,
                ply + 1,
            );
            self.null_moves[ply] = false;
            board.unmake_null(undo);
            self.path.pop();
            if self.stopped {
                return 0;
            }
            if score >= beta {
                // A mate found after passing isn't a real mate.
                return if score >= MATE_BOUND { beta } else { score };
            }
        }

        // Not in check, where the line is a ply deeper already: both together
        // would never let a series of checks come to an end.
        let singular = if in_check {
            None
        } else {
            self.singular_move(board, tt_entry, depth, ply)
        };
        if self.stopped {
            return 0;
        }

        let mut moves = generate_pseudo_legal_moves(board);
        let mut scores = [0; MAX_MOVES];
        for (score, &m) in scores.iter_mut().zip(moves.iter()) {
            *score = self.order_score(board, m, tt_move, ply);
        }

        let original_alpha = alpha;
        let mut best_score = -INFINITY;
        let mut best_move = None;
        let mut legal_moves = 0;
        let mut quiets_tried = 0;
        // The quiet moves searched so far, for `record_quiet_cutoff`.
        let mut failed_quiets = [Move::new(0, 0, MoveFlag::Quiet); MAX_FAILED_QUIETS];
        let mut failed = 0;

        for i in 0..moves.len() {
            pick_next(&mut moves, &mut scores, i);
            let m = moves[i];
            if Some(m) == excluded {
                continue;
            }
            if is_root && !self.root_filter.is_empty() && !self.root_filter.contains(&m) {
                continue;
            }
            let quiet = !is_tactical(board, m);
            let parent_hash = board.hash;
            let mover = board.side;
            // Play the move on this board. Every way out of this iteration
            // below takes it back with `unmake` first.
            let parent_squares = board.grid;
            let undo = board.make(m);
            if crate::movegen::in_check(board, mover) {
                board.unmake(m, undo);
                continue;
            }
            legal_moves += 1;
            // Whether the move gives check: the side now to move is in check.
            let checks = crate::movegen::in_check(board, board.side);

            // Late move pruning: near the leaves, once enough quiet moves have
            // been tried, the rest (ordered last for a reason) are skipped.
            // Half as many when not improving.
            if zero_window
                && !in_check
                && quiet
                && !checks
                && depth <= LMP_MAX_DEPTH
                && best_score > -MATE_BOUND
                && quiets_tried
                    >= LMP_QUIETS_PER_DEPTH * depth as usize / if improving { 1 } else { 2 }
            {
                board.unmake(m, undo);
                continue;
            }
            if quiet {
                quiets_tried += 1;
            }

            // Futility pruning: near the leaves, a quiet move can't lift a
            // position that's this far below alpha, so don't search it. The
            // first move is always searched, so the node keeps a real score.
            if zero_window
                && legal_moves > 1
                && !in_check
                && quiet
                && !checks
                && depth <= FUTILITY_MAX_DEPTH
                && alpha.abs() < MATE_BOUND
                && static_eval + FUTILITY_MARGIN * depth <= alpha
            {
                board.unmake(m, undo);
                continue;
            }

            // Only now that the move is really searched: the pruned ones above
            // never need their evaluation.
            self.update_accumulators(&parent_squares, board, ply);
            self.path.push(parent_hash);
            self.played[ply] = previous_move_index(&parent_squares, m);
            let score = if legal_moves == 1 {
                // The hash move comes first, so only the first can be singular.
                let extension = i32::from(Some(m) == singular);
                -self.negamax(board, depth - 1 + extension, -beta, -alpha, ply + 1)
            } else {
                // Late move reduction: a quiet move this late in the ordering
                // rarely beats alpha, so try it shallower first. Not for
                // captures, promotions, killers, checks, or when in check.
                let reduce = depth >= LMR_MIN_DEPTH
                    && legal_moves > LMR_FULL_DEPTH_MOVES
                    && !in_check
                    && quiet
                    && !self.killers[ply].contains(&Some(m))
                    && !checks;
                let mut probe = alpha + 1;
                if reduce {
                    let row = (depth as usize).min(LMR_TABLE_SIZE - 1);
                    let column = legal_moves.min(LMR_TABLE_SIZE - 1);
                    // Leave the reduced search a ply of its own.
                    let reduction = (self.reductions[row][column] as i32 + i32::from(!improving))
                        .min(depth - 2);
                    probe =
                        -self.negamax(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);
                }
                // Zero-window search: just prove the move is no better than
                // alpha. Skipped if the reduced search already did.
                if probe > alpha {
                    probe = -self.negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1);
                }
                if probe > alpha && probe < beta {
                    -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
                } else {
                    probe
                }
            };
            self.path.pop();
            board.unmake(m, undo);

            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = Some(m);
            }
            if score > alpha {
                alpha = score;
                self.update_pv(ply, m);
            }
            if score >= beta {
                if quiet {
                    self.record_quiet_cutoff(board, m, &failed_quiets[..failed], depth, ply);
                }
                break;
            }
            if quiet && failed < MAX_FAILED_QUIETS {
                failed_quiets[failed] = m;
                failed += 1;
            }
        }

        if excluded.is_some() {
            // `alpha` when there's no other move at all: none is good enough.
            return if legal_moves == 0 { alpha } else { best_score };
        }
        if legal_moves == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        // With `go searchmoves` the root's result covers only the listed moves,
        // so a later search mustn't take it for the position's real score.
        if is_root && !self.root_filter.is_empty() {
            return best_score;
        }
        self.tt.store(
            board.hash,
            depth,
            score_to_tt(best_score, ply),
            bound_of(best_score, original_alpha, beta),
            best_move,
        );
        best_score
    }

    /// The hash move, if a shallower search says every other move is clearly
    /// worse: the whole line hangs on it, so it's worth a closer look.
    fn singular_move(
        &mut self,
        board: &mut Board,
        tt_entry: Option<Entry>,
        depth: i32,
        ply: usize,
    ) -> Option<Move> {
        // Past twice the iteration's depth no more extensions, so that a long
        // forced line can't make the search explode.
        if ply == 0 || depth < SINGULAR_MIN_DEPTH || ply as i32 >= 2 * self.root_depth {
            return None;
        }
        let entry = tt_entry?;
        let m = entry.best_move?;
        // The hash score must be a real one or a minimum: a maximum doesn't say
        // that the move is any good.
        if entry.bound == Bound::Upper
            || entry.depth < depth - SINGULAR_MAX_DEPTH_GAP
            || entry.score.abs() >= MATE_BOUND
        {
            return None;
        }
        let target = entry.score - SINGULAR_MARGIN * depth;
        self.excluded[ply] = Some(m);
        let score = self.negamax(board, (depth - 1) / 2, target - 1, target, ply);
        self.excluded[ply] = None;
        (score < target).then_some(m)
    }

    /// Searches captures and promotions only (all moves when in check) until the
    /// position is quiet, so the static evaluation isn't fooled by a hanging piece.
    fn quiescence(&mut self, board: &mut Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.pv[ply].clear();
        if self.should_stop() {
            return 0;
        }
        #[cfg(debug_assertions)]
        board.assert_consistent();
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);
        if ply >= MAX_PLY - 1 {
            return self.evaluate(board, ply);
        }

        // The result of any earlier search of this position will do: it looked
        // at least as far as this one would.
        let tt_entry = self.tt.probe(board.hash);
        let tt_move = tt_entry.and_then(|e| e.best_move);
        if let Some(score) = tt_entry.and_then(|e| usable_score(&e, 0, alpha, beta, ply)) {
            return score;
        }

        let original_alpha = alpha;
        let mut best_move = None;
        let in_check = in_check(board, board.side);
        let mut best_score = if in_check {
            -MATE + ply as i32
        } else {
            // "Stand pat": the side to move can usually decline to capture.
            let stand_pat = self.evaluate(board, ply);
            if stand_pat >= beta {
                return stand_pat;
            }
            alpha = alpha.max(stand_pat);
            stand_pat
        };

        let mut moves = generate_pseudo_legal_moves(board);
        if !in_check {
            moves.retain(|m| is_tactical(board, m));
        }
        let mut scores = [0; MAX_MOVES];
        for (score, &m) in scores.iter_mut().zip(moves.iter()) {
            *score = self.order_score(board, m, tt_move, ply);
        }

        for i in 0..moves.len() {
            pick_next(&mut moves, &mut scores, i);
            // Captures that lose material in the exchange can't help here (we
            // could just stand pat), so skip them. Not when in check, where
            // every move is searched.
            // order_score already ran SEE on plain captures: a losing one got
            // ORDER_LOSING_CAPTURE, the only negative score a capture gets.
            // Promotions were scored without SEE, so they get it here.
            let losing = match moves[i].flag {
                MoveFlag::Promotion(_) => see(board, moves[i], &SEE_VALUE) < 0,
                _ => scores[i] < 0,
            };
            if !in_check && losing {
                continue;
            }
            let mover = board.side;
            let parent_squares = board.grid;
            let undo = board.make(moves[i]);
            if crate::movegen::in_check(board, mover) {
                board.unmake(moves[i], undo);
                continue;
            }
            self.update_accumulators(&parent_squares, board, ply);
            self.played[ply] = previous_move_index(&parent_squares, moves[i]);
            let score = -self.quiescence(board, -beta, -alpha, ply + 1);
            board.unmake(moves[i], undo);
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = Some(moves[i]);
            }
            if score > alpha {
                alpha = score;
            }
            if score >= beta {
                break;
            }
        }
        self.tt.store_shallow(
            board.hash,
            score_to_tt(best_score, ply),
            bound_of(best_score, original_alpha, beta),
            best_move,
        );
        best_score
    }

    fn should_stop(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if self.node_limit.is_some_and(|limit| self.nodes >= limit) {
            self.stopped = true;
        } else if self.nodes.is_multiple_of(CHECK_INTERVAL) && !self.finishing_depth_one {
            let out_of_time = self
                .budget
                .hard
                .is_some_and(|hard| self.start.elapsed() >= hard);
            self.stopped = out_of_time || self.stop_signal.load(Ordering::Relaxed);
            self.publish_nodes();
        }
        self.stopped
    }

    /// Whether the move made at `ply` was a null move. `usize::MAX` (the root's
    /// parent) is never one.
    fn null_move_at(&self, ply: usize) -> bool {
        self.null_moves.get(ply).copied().unwrap_or(false)
    }

    /// 50-move rule, repetition (one repeat counts, which is standard inside a
    /// search) and insufficient material.
    fn is_draw(&self, board: &Board) -> bool {
        if board.is_insufficient_material() {
            return true;
        }
        // 50-move rule, except that a checkmate on the 100th half-move still
        // wins (FIDE Laws 9.3). This runs rarely, so generating moves is fine.
        if board.halfmove_clock >= 100 {
            let checkmated = in_check(board, board.side) && legal_moves(board).is_empty();
            return !checkmated;
        }
        // Only positions with the same side to move, since the last capture or
        // pawn move, can repeat.
        let n = self.path.len();
        let reach = (board.halfmove_clock as usize).min(n);
        (2..=reach)
            .step_by(2)
            .any(|back| self.path[n - back] == board.hash)
    }

    fn order_score(&self, board: &Board, m: Move, tt_move: Option<Move>, ply: usize) -> i32 {
        if Some(m) == tt_move {
            return ORDER_TT_MOVE;
        }
        if let MoveFlag::Promotion(kind) = m.flag {
            return if kind == PieceType::Queen {
                ORDER_QUEEN_PROMOTION
            } else {
                ORDER_UNDER_PROMOTION
            };
        }
        if let Some(victim) = captured_piece(board, m) {
            let attacker = board.grid[m.from()].map_or(PieceType::Pawn, |p| p.kind);
            let mvv_lva =
                10 * ORDER_PIECE_VALUE[victim.index()] - ORDER_PIECE_VALUE[attacker.index()];
            // A capture that loses material in the exchange goes last.
            let base = if see(board, m, &SEE_VALUE) < 0 {
                ORDER_LOSING_CAPTURE
            } else {
                ORDER_CAPTURE
            };
            return base + mvv_lva;
        }
        if let Some(slot) = self.killers[ply].iter().position(|&k| k == Some(m)) {
            return ORDER_KILLERS[slot];
        }
        let as_reply = self
            .reply_slot(board, m, ply)
            .map_or(0, |(row, column)| self.reply_history[row][column] as i32);
        self.history[m.from()][m.to()] + as_reply
    }

    /// Where `reply_history` keeps `m`, played at `ply` on `board`. `None` at
    /// the root and after a null move, where there's no move to reply to.
    fn reply_slot(&self, board: &Board, m: Move, ply: usize) -> Option<(usize, usize)> {
        let row = self.played[ply.checked_sub(1)?]?;
        let piece = board.grid[m.from()]?;
        Some((row, piece.kind.index() * 64 + m.to()))
    }

    /// Rewards a quiet move that caused a beta cutoff, and marks down the ones
    /// tried before it without success. `board` is the position before the move.
    fn record_quiet_cutoff(
        &mut self,
        board: &Board,
        m: Move,
        failed: &[Move],
        depth: i32,
        ply: usize,
    ) {
        let killers = &mut self.killers[ply];
        if killers[0] != Some(m) {
            killers[1] = killers[0];
            killers[0] = Some(m);
        }
        self.adjust_history(board, m, depth * depth, ply);
        for &other in failed {
            self.adjust_history(board, other, -depth * depth, ply);
        }
    }

    fn adjust_history(&mut self, board: &Board, m: Move, bonus: i32, ply: usize) {
        let general = &mut self.history[m.from()][m.to()];
        *general = nudge(*general, bonus, HISTORY_LIMIT);
        if let Some((row, column)) = self.reply_slot(board, m, ply) {
            let reply = &mut self.reply_history[row][column];
            *reply = nudge(*reply as i32, bonus, REPLY_HISTORY_LIMIT) as i16;
        }
    }

    fn age_history(&mut self) {
        self.history.iter_mut().flatten().for_each(|h| *h /= 2);
    }

    /// `pv[ply] = m` followed by the child's line `pv[ply + 1]`.
    fn update_pv(&mut self, ply: usize, m: Move) {
        let (head, tail) = self.pv.split_at_mut(ply + 1);
        let line = &mut head[ply];
        line.clear();
        line.push(m);
        line.extend_from_slice(&tail[0]);
    }
}

fn reduction_table() -> [[u8; LMR_TABLE_SIZE]; LMR_TABLE_SIZE] {
    std::array::from_fn(|depth| {
        std::array::from_fn(|number| {
            let logs = (depth.max(1) as f64).ln() * (number.max(1) as f64).ln();
            (logs / LMR_DIVISOR).max(1.0) as u8
        })
    })
}

/// The row of `reply_history` for `m`, given the squares before it was played.
fn previous_move_index(squares: &[Option<Piece>; 64], m: Move) -> Option<usize> {
    let piece = squares[m.from()]?;
    Some((piece.color.index() * 6 + piece.kind.index()) * 64 + m.to())
}

/// Moves a history score up or down by `bonus`, less the closer it already is
/// to the limit on that side. It can then never pass the limit, so the tables
/// don't have to be halved in the middle of a search.
/// origin: algorithm — exponential approach to a limit.
fn nudge(score: i32, bonus: i32, limit: i32) -> i32 {
    let bonus = bonus.clamp(-limit, limit);
    score + bonus - score * bonus.abs() / limit
}

/// Moves the highest-scored remaining move to `index` (lazy selection sort: a
/// cutoff often comes early, so there's no point sorting the whole list).
fn pick_next(moves: &mut [Move], scores: &mut [i32], index: usize) {
    let best = (index..moves.len())
        .max_by_key(|&i| scores[i])
        .unwrap_or(index);
    moves.swap(index, best);
    scores.swap(index, best);
}

/// Whether `side` has a knight, bishop, rook or queen: with only pawns (and
/// the king), passing can be better than any move, so null moves are unsafe.
fn has_pieces(board: &Board, side: Color) -> bool {
    let p = &board.pieces[side.index()];
    [
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ]
    .iter()
    .any(|&kind| p[kind.index()] != 0)
}

/// The score in `entry`, if its search was deep enough and it settles a node
/// with this window without searching.
fn usable_score(entry: &Entry, depth: i32, alpha: i32, beta: i32, ply: usize) -> Option<i32> {
    let score = score_from_tt(entry.score, ply);
    let settles = match entry.bound {
        Bound::Exact => true,
        Bound::Lower => score >= beta,
        Bound::Upper => score <= alpha,
    };
    (entry.depth >= depth && settles).then_some(score)
}

/// What a finished search of the window `alpha..beta` says about the real score.
fn bound_of(score: i32, alpha: i32, beta: i32) -> Bound {
    if score >= beta {
        Bound::Lower
    } else if score > alpha {
        Bound::Exact
    } else {
        Bound::Upper
    }
}

/// Mate scores are stored relative to the node (not the root), so they stay
/// correct when the same position is reached at a different ply.
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

/// A different number each call, without a random-number crate: the standard
/// library seeds every `RandomState` (the hasher behind `HashMap`) randomly.
fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::piece::Color;

    fn search(fen: &str, depth: i32) -> (Option<Move>, i32) {
        let board = Board::from_fen(fen).unwrap();
        let mut searcher = Searcher::new(16, Arc::new(AtomicBool::new(false)));
        let limits = Limits {
            depth: Some(depth),
            ..Limits::default()
        };
        let mut last_score = 0;
        let best = searcher.search(&board, &[], &limits, |r| last_score = r.score);
        (best, last_score)
    }

    #[test]
    fn finds_back_rank_mate_in_one() {
        let (best, score) = search("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 3);
        assert_eq!(best.unwrap().to_string(), "a1a8");
        assert_eq!(score, MATE - 1);
    }

    #[test]
    fn finds_rook_ladder_mate_in_two() {
        // 1. Rb7 Kg8 2. Ra8#
        let (_, score) = search("7k/8/8/8/8/8/1R6/R3K3 w - - 0 1", 5);
        assert_eq!(score, MATE - 3);
    }

    #[test]
    fn knows_when_it_is_getting_mated() {
        // Black to move, and White mates next move whatever Black does.
        let (_, score) = search("7k/1R6/8/8/8/8/8/R3K3 b - - 0 1", 4);
        assert_eq!(score, -(MATE - 2));
    }

    #[test]
    fn takes_a_hanging_queen() {
        let (best, _) = search("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 3);
        assert_eq!(best.unwrap().to_string(), "d1d5");
    }

    #[test]
    fn checkmated_or_stalemated_has_no_move() {
        assert_eq!(search("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", 3).0, None);
        assert_eq!(search("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 3).0, None);
    }

    #[test]
    fn prefers_mate_over_stalemate() {
        // Most quiet queen moves here stalemate Black; Qc8 and Qe8 are mate.
        // Either is right, and which one is found first depends on the order
        // moves are generated in, so the test checks for mate, not a move.
        let fen = "7k/8/4Q1K1/8/8/8/8/8 w - - 0 1";
        let (best, score) = search(fen, 4);
        let after =
            crate::movegen::try_move(&Board::from_fen(fen).unwrap(), best.unwrap()).unwrap();
        assert!(legal_moves(&after).is_empty() && in_check(&after, Color::Black));
        assert_eq!(score, MATE - 1);
    }

    #[test]
    fn checkmate_beats_the_fifty_move_rule() {
        // Qb8 is mate and is the 100th half-move without a capture or pawn
        // move. The mate stands; it isn't a draw.
        let (best, score) = search("7k/8/6K1/8/8/8/8/1Q6 w - - 99 120", 3);
        assert_eq!(best.unwrap().to_string(), "b1b8");
        assert_eq!(score, MATE - 1);
        // Without a mate, the 100th half-move is a draw.
        let (_, score) = search("7k/8/8/8/8/8/8/KR6 w - - 99 120", 3);
        assert_eq!(score, 0);
    }

    #[test]
    fn finds_the_only_good_move() {
        // White's queen is attacked, and taking the rook is mate: nothing else
        // comes close.
        let fen = "3r2k1/5ppp/8/8/8/8/3Q1PPP/6K1 w - - 0 1";
        let mut board = Board::from_fen(fen).unwrap();
        let mut searcher = Searcher::new(1, Arc::new(AtomicBool::new(false)));
        searcher.root_depth = SINGULAR_MIN_DEPTH;
        let moves = legal_moves(&board);
        let find = |name: &str| *moves.iter().find(|m| m.to_string() == name).unwrap();
        let mut singular = |name: &str, score: i32| {
            let entry = Entry {
                key: board.hash,
                best_move: Some(find(name)),
                score,
                depth: SINGULAR_MIN_DEPTH,
                bound: Bound::Exact,
            };
            let found = searcher.singular_move(&mut board, Some(entry), SINGULAR_MIN_DEPTH, 1);
            assert!(searcher.excluded.iter().all(Option::is_none));
            found
        };
        assert_eq!(singular("d2d8", 900), Some(find("d2d8")));
        // A quiet king move with the same score isn't the only good one: the
        // capture is at least as good.
        assert_eq!(singular("g1f1", -900), None);
    }

    #[test]
    fn detects_repetition() {
        let mut board = Board::starting_position();
        let mut searcher = Searcher::new(1, Arc::new(AtomicBool::new(false)));
        for text in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            let m = legal_moves(&board)
                .into_iter()
                .find(|m| m.to_string() == text)
                .unwrap();
            searcher.path.push(board.hash);
            board.make_move(m);
        }
        assert!(searcher.is_draw(&board));
        searcher.path.remove(0);
        assert!(!searcher.is_draw(&board));
    }

    /// In debug builds every node checks the board (`assert_consistent`), so
    /// this walks a few thousand nodes of tricky positions through make/unmake
    /// with that check on. (`cargo test` without `--release` runs it fully.)
    #[test]
    fn search_keeps_the_board_consistent() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "4k3/1P6/8/3pP3/8/8/5p2/4K1N1 w - d6 0 40",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let before = board.clone();
            let mut searcher = Searcher::new(4, Arc::new(AtomicBool::new(false)));
            let limits = Limits {
                nodes: Some(20_000),
                ..Limits::default()
            };
            assert!(searcher.search(&board, &[], &limits, |_| {}).is_some());
            assert_eq!(board, before);
        }
    }

    #[test]
    fn finishes_depth_one_even_if_stopped_at_once() {
        // `stop` already set when the search starts: before this fix the
        // engine played its first legal move here instead of the mate.
        let board = Board::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(16, Arc::new(AtomicBool::new(true)));
        let mut depths = Vec::new();
        let best = searcher.search(&board, &[], &Limits::default(), |r| depths.push(r.depth));
        assert_eq!(best.unwrap().to_string(), "a1a8");
        assert_eq!(depths, [1]);
    }

    #[test]
    fn later_and_deeper_moves_are_reduced_more() {
        let table = reduction_table();
        assert_eq!(table[LMR_MIN_DEPTH as usize][LMR_FULL_DEPTH_MOVES + 1], 1);
        assert_eq!(table[6][10], 2);
        for depth in 1..LMR_TABLE_SIZE {
            for number in 1..LMR_TABLE_SIZE {
                assert!(table[depth][number] >= table[depth - 1][number]);
                assert!(table[depth][number] >= table[depth][number - 1]);
            }
        }
    }

    #[test]
    fn history_approaches_its_limits_and_never_passes_them() {
        for limit in [HISTORY_LIMIT, REPLY_HISTORY_LIMIT] {
            assert_eq!(nudge(0, 9, limit), 9);
            for sign in [1, -1] {
                let mut score = -sign * limit;
                for bonus in [1, 100, 128 * 128, i16::MAX as i32].repeat(1000) {
                    let next = nudge(score, sign * bonus, limit);
                    assert!((next - score) * sign >= 0 && next.abs() <= limit);
                    score = next;
                }
                assert_eq!(score, sign * limit);
            }
        }
        // Quiet moves must stay between the killers and the losing captures.
        const { assert!(HISTORY_LIMIT + REPLY_HISTORY_LIMIT < ORDER_KILLERS[1]) };
        const { assert!(ORDER_LOSING_CAPTURE + 9_500 < -HISTORY_LIMIT - REPLY_HISTORY_LIMIT) };
        const { assert!(REPLY_HISTORY_LIMIT <= i16::MAX as i32) };
    }

    #[test]
    fn a_reply_is_only_rewarded_after_the_same_move() {
        let mut searcher = Searcher::new(1, Arc::new(AtomicBool::new(false)));
        let mut board = Board::from_fen(crate::board::START_FEN).unwrap();
        let find = |board: &Board, name: &str| {
            let moves = legal_moves(board);
            *moves.iter().find(|m| m.to_string() == name).unwrap()
        };
        // After 1. e4, the reply Nf6 causes a cutoff.
        let e4 = find(&board, "e2e4");
        let after_e4 = previous_move_index(&board.grid, e4);
        let after_d4 = previous_move_index(&board.grid, find(&board, "d2d4"));
        board.make(e4);
        let knight = find(&board, "g8f6");
        searcher.played[0] = after_e4;
        let pawn = find(&board, "a7a6");
        searcher.record_quiet_cutoff(&board, knight, &[pawn], 5, 1);
        searcher.killers[1] = [None; 2];
        // The move tried before it goes down by as much.
        assert_eq!(searcher.order_score(&board, pawn, None, 1), -50);

        // Both tables count after 1. e4, only the general one otherwise.
        assert_eq!(searcher.order_score(&board, knight, None, 1), 50);
        for previous in [after_d4, None] {
            searcher.played[0] = previous;
            assert_eq!(searcher.order_score(&board, knight, None, 1), 25);
        }
        searcher.forget_game();
        searcher.played[0] = after_e4;
        assert_eq!(searcher.order_score(&board, knight, None, 1), 0);
    }

    #[test]
    fn searchmoves_and_mate() {
        let board = Board::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(4, Arc::new(AtomicBool::new(false)));
        // Ra8 mates, but only king moves are allowed.
        let limits = Limits {
            depth: Some(4),
            searchmoves: vec!["g1f1".into(), "g1h1".into()],
            ..Limits::default()
        };
        let best = searcher.search(&board, &[], &limits, |_| {}).unwrap();
        assert!(["g1f1", "g1h1"].contains(&best.to_string().as_str()));
        // That result isn't the position's: the table must not keep it.
        assert!(searcher.tt.probe(board.hash).is_none());
        // A list with no legal move is ignored.
        let limits = Limits {
            depth: Some(3),
            searchmoves: vec!["e2e4".into()],
            ..Limits::default()
        };
        let best = searcher.search(&board, &[], &limits, |_| {}).unwrap();
        assert_eq!(best.to_string(), "a1a8");
        // go mate 1: finds it and stops at 2 plies.
        let limits = Limits {
            mate: Some(1),
            ..Limits::default()
        };
        let mut depth = 0;
        let best = searcher
            .search(&board, &[], &limits, |r| depth = r.depth)
            .unwrap();
        assert_eq!(best.to_string(), "a1a8");
        assert!(depth <= 2);
    }

    #[test]
    fn respects_node_limit() {
        let board = Board::starting_position();
        let mut searcher = Searcher::new(16, Arc::new(AtomicBool::new(false)));
        let limits = Limits {
            nodes: Some(5_000),
            ..Limits::default()
        };
        assert!(searcher.search(&board, &[], &limits, |_| {}).is_some());
        assert!(searcher.nodes <= 5_000);
    }

    /// Plays SoberChess (depth 3) against a random mover, DrunkChess style.
    /// Slow, so opt-in: `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn beats_a_random_mover() {
        let mut rng_state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut random_index = |n: usize| {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            (rng_state % n as u64) as usize
        };
        let limits = Limits {
            depth: Some(3),
            ..Limits::default()
        };

        let (mut wins, mut draws, mut losses) = (0, 0, 0);
        for game in 0..10 {
            let engine_color = if game % 2 == 0 {
                crate::piece::Color::White
            } else {
                crate::piece::Color::Black
            };
            let mut searcher = Searcher::new(16, Arc::new(AtomicBool::new(false)));
            let mut board = Board::starting_position();
            let mut history: Vec<u64> = Vec::new();

            let result = loop {
                let moves = legal_moves(&board);
                if moves.is_empty() {
                    break if !in_check(&board, board.side) {
                        0
                    } else if board.side == engine_color {
                        -1
                    } else {
                        1
                    };
                }
                let repetitions = history.iter().filter(|&&h| h == board.hash).count();
                if board.halfmove_clock >= 100
                    || board.is_insufficient_material()
                    || repetitions >= 2
                    || history.len() >= 400
                {
                    break 0;
                }
                let m = if board.side == engine_color {
                    searcher.search(&board, &history, &limits, |_| {}).unwrap()
                } else {
                    moves[random_index(moves.len())]
                };
                history.push(board.hash);
                board.make_move(m);
            };
            match result {
                1 => wins += 1,
                0 => draws += 1,
                _ => losses += 1,
            }
        }
        println!("vs random: +{wins} ={draws} -{losses}");
        assert_eq!(losses, 0);
        assert!(wins >= 9, "+{wins} ={draws} -{losses}");
    }
}
