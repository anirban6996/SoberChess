//! Static evaluation, in centipawns from the side to move's point of view.
//!
//! Each term has a middlegame (MG) and an endgame (EG) value. They're blended by
//! game phase (how much non-pawn material is left), so for example the king is
//! told to hide in the middlegame and to centralise in the endgame.
//!
//! The tunable numbers live in src/weights.rs (written by `sober-chess tune`,
//! see tune.rs), each tagged with where its value came from (`origin:`, see
//! docs/ORIGINS.md). The evaluation is a sum of weights, which is what makes
//! it tunable: `evaluate_terms` lists which weights a position uses.

use crate::bitboard::{file_mask, row_mask};
use crate::board::Board;
use crate::piece::{Color, PieceType};

/// Hooks for the browser lab (`lab/`), which shows each term of the evaluation.
/// They compile to nothing in the engine itself.
macro_rules! lab {
    ($($hook:tt)*) => {
        #[cfg(sober_lab)]
        crate::trace::$($hook)*;
    };
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// A weight's middlegame and endgame value, in centipawns.
pub type Pair = [i32; 2];

// Where each term's weights sit in `WEIGHTS` (src/weights.rs). Tables are
// laid out for White with rank 8 first (square 0 = a8), exactly as the board
// looks; Black uses the same tables mirrored.

/// 6 pieces: pawn, knight, bishop, rook, queen, king (`PieceType::index()`).
pub const MATERIAL: usize = 0;
/// 6 pieces x 64 squares.
pub const PIECE_SQUARE: usize = MATERIAL + 6;
pub const BISHOP_PAIR: usize = PIECE_SQUARE + 6 * 64;
/// 8 relative ranks (index 1 = 2nd rank, 6 = 7th rank).
pub const PASSED_PAWN: usize = BISHOP_PAIR + 1;
/// Applied to every pawn on a file that has more than one pawn of its color.
pub const DOUBLED_PAWN: usize = PASSED_PAWN + 8;
/// Applied to a pawn with no friendly pawns on either neighbouring file.
pub const ISOLATED_PAWN: usize = DOUBLED_PAWN + 1;
/// Rook on a file with no pawns at all.
pub const ROOK_OPEN_FILE: usize = ISOLATED_PAWN + 1;
/// Rook on a file with no pawns of its own color.
pub const ROOK_SEMI_OPEN_FILE: usize = ROOK_OPEN_FILE + 1;
pub const NUM_WEIGHTS: usize = ROOK_SEMI_OPEN_FILE + 1;

include!("weights.rs");

// ---------------------------------------------------------------------------
// Fixed parameters (not tuned)
// ---------------------------------------------------------------------------

/// How much each piece counts towards "middlegame-ness". 24 = full middlegame.
///
/// origin: copied — the usual phase scheme (N 1, B 1, R 2, Q 4, total 24),
/// from Fruit and used by PeSTO and many engines since. MAX_PHASE is derived:
/// 8 minor pieces·1 + 4 rooks·2 + 2 queens·4 = 24.
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub const MAX_PHASE: i32 = 24;

/// "Mop-up" for pawnless endings where one side is clearly winning (e.g. KR vs K):
/// push the losing king to the edge and bring the winning king closer.
/// Not tuned: it's not a sum of weights, and the tuner skips pawnless positions.
///
/// origin: copied (idea and the `14 - distance` form) — Chess Programming
/// Wiki, "Mop-up Evaluation", which uses weights 4.7 and 1.6. 14 is derived:
/// the largest Manhattan distance on the board.
/// origin: guess (the 400, 10 and 4 here).
const MOP_UP_MIN_ADVANTAGE: i32 = 400;
const MOP_UP_EDGE_WEIGHT: i32 = 10;
const MOP_UP_KING_PROXIMITY_WEIGHT: i32 = 4;

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// What the evaluation does with each term it finds in a position. The engine
/// adds up the weights (`Totals`); the tuner records which weights a position
/// uses, so it can re-score it for any weights without evaluating it again.
/// `evaluate_terms` is generic over this, so the engine's version compiles
/// to plain additions.
pub trait Terms {
    /// `color` scores weight number `index` once.
    fn add(&mut self, color: Color, index: usize);
}

/// Running middlegame/endgame totals for each side, indexed by `Color::index()`.
#[derive(Default)]
struct Totals {
    mg: [i32; 2],
    eg: [i32; 2],
}

impl Terms for Totals {
    fn add(&mut self, color: Color, index: usize) {
        let [mg, eg] = WEIGHTS[index];
        self.mg[color.index()] += mg;
        self.eg[color.index()] += eg;
    }
}

/// Adds the term to `terms`, and shows it in the browser lab.
fn term<T: Terms>(
    terms: &mut T,
    name: &'static str,
    square: Option<usize>,
    color: Color,
    index: usize,
) {
    terms.add(color, index);
    lab!(eval_term(
        name,
        square,
        color,
        WEIGHTS[index][0],
        WEIGHTS[index][1]
    ));
    let _ = (name, square); // only used by the lab
}

/// Pawn counts per file for each side, indexed `[color][file]`.
type PawnFiles = [[u8; 8]; 2];

/// Tables are laid out for White; Black reads the vertically mirrored square.
fn table_index(square: usize, color: Color) -> usize {
    match color {
        Color::White => square,
        Color::Black => square ^ 56,
    }
}

/// Rank counted from the piece's own side: 0 = its back rank, 7 = promotion rank.
fn relative_rank(square: usize, color: Color) -> usize {
    match color {
        Color::White => 7 - square / 8,
        Color::Black => square / 8,
    }
}

/// What the tapered blend and mop-up need besides the terms.
pub struct Shape {
    /// 0 (bare kings and pawns) to `MAX_PHASE` (all pieces on the board).
    pub phase: i32,
    pub no_pawns: bool,
}

/// Finds every term in the position and passes it to `terms`.
pub fn evaluate_terms<T: Terms>(board: &Board, terms: &mut T) -> Shape {
    let mut phase = 0;
    let mut bishops = [0; 2];

    let mut pawn_files: PawnFiles = [[0; 8]; 2];
    for (square, piece) in board.grid.iter().enumerate() {
        if let Some(p) = piece.filter(|p| p.kind == PieceType::Pawn) {
            pawn_files[p.color.index()][square % 8] += 1;
        }
    }

    for (square, piece) in board.grid.iter().enumerate() {
        let Some(piece) = *piece else { continue };
        let kind = piece.kind.index();
        let t = table_index(square, piece.color);
        term(
            terms,
            "material",
            Some(square),
            piece.color,
            MATERIAL + kind,
        );
        term(
            terms,
            "piece-square",
            Some(square),
            piece.color,
            PIECE_SQUARE + kind * 64 + t,
        );
        phase += PHASE_WEIGHT[kind];

        match piece.kind {
            PieceType::Pawn => evaluate_pawn(board, square, piece.color, &pawn_files, terms),
            PieceType::Rook => evaluate_rook(square, piece.color, &pawn_files, terms),
            PieceType::Bishop => bishops[piece.color.index()] += 1,
            _ => {}
        }
    }

    for color in [Color::White, Color::Black] {
        if bishops[color.index()] >= 2 {
            term(terms, "bishop pair", None, color, BISHOP_PAIR);
        }
    }

    Shape {
        phase: phase.min(MAX_PHASE),
        no_pawns: pawn_files.iter().flatten().all(|&n| n == 0),
    }
}

pub fn evaluate(board: &Board) -> i32 {
    let mut totals = Totals::default();
    let shape = evaluate_terms(board, &mut totals);

    let phase = shape.phase;
    let mg = totals.mg[0] - totals.mg[1];
    let eg = totals.eg[0] - totals.eg[1];
    let mut score = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;

    lab!(eval_blend(phase, mg, eg, score));

    if shape.no_pawns {
        score += mop_up(board, score);
        lab!(eval_mop_up(score));
    }

    match board.side {
        Color::White => score,
        Color::Black => -score,
    }
}

fn evaluate_pawn<T: Terms>(
    board: &Board,
    square: usize,
    color: Color,
    pawn_files: &PawnFiles,
    terms: &mut T,
) {
    let file = square % 8;
    let own = &pawn_files[color.index()];
    let neighbour_files = file.saturating_sub(1)..=(file + 1).min(7);

    if own[file] > 1 {
        term(terms, "doubled pawn", Some(square), color, DOUBLED_PAWN);
    }
    if neighbour_files.clone().all(|f| f == file || own[f] == 0) {
        term(terms, "isolated pawn", Some(square), color, ISOLATED_PAWN);
    }
    if is_passed(board, square, color) {
        let rank = relative_rank(square, color);
        term(
            terms,
            "passed pawn",
            Some(square),
            color,
            PASSED_PAWN + rank,
        );
    }
}

/// A pawn is passed when no enemy pawn stands in front of it on its own or a
/// neighbouring file.
fn is_passed(board: &Board, square: usize, color: Color) -> bool {
    let file = square % 8;
    let row = square / 8;
    let mut files = file_mask(file);
    if file > 0 {
        files |= file_mask(file - 1);
    }
    if file < 7 {
        files |= file_mask(file + 1);
    }
    // Rows strictly in front of the pawn. White moves toward row 0.
    let ahead = (0..8)
        .filter(|&r| match color {
            Color::White => r < row,
            Color::Black => r > row,
        })
        .fold(0, |set, r| set | row_mask(r));
    let enemy_pawns = board.pieces_of(PieceType::Pawn, color.opposite());
    enemy_pawns & files & ahead == 0
}

fn evaluate_rook<T: Terms>(square: usize, color: Color, pawn_files: &PawnFiles, terms: &mut T) {
    let file = square % 8;
    let own = pawn_files[color.index()][file];
    let enemy = pawn_files[color.opposite().index()][file];
    if own == 0 && enemy == 0 {
        term(
            terms,
            "rook on open file",
            Some(square),
            color,
            ROOK_OPEN_FILE,
        );
    } else if own == 0 {
        term(
            terms,
            "rook on semi-open file",
            Some(square),
            color,
            ROOK_SEMI_OPEN_FILE,
        );
    }
}

/// Extra score (White's point of view) for the winning side in a pawnless ending.
fn mop_up(board: &Board, white_score: i32) -> i32 {
    if white_score.abs() < MOP_UP_MIN_ADVANTAGE {
        return 0;
    }
    let winner = if white_score > 0 {
        Color::White
    } else {
        Color::Black
    };
    let (Some(winner_king), Some(loser_king)) = (
        board.king_square(winner),
        board.king_square(winner.opposite()),
    ) else {
        return 0;
    };

    let bonus = MOP_UP_EDGE_WEIGHT * distance_from_centre(loser_king)
        + MOP_UP_KING_PROXIMITY_WEIGHT * (14 - manhattan_distance(winner_king, loser_king));
    match winner {
        Color::White => bonus,
        Color::Black => -bonus,
    }
}

/// 0 for the four centre squares, up to 6 for the corners.
fn distance_from_centre(square: usize) -> i32 {
    let file = (square % 8) as i32;
    let row = (square / 8) as i32;
    (3 - file).max(file - 4) + (3 - row).max(row - 4)
}

fn manhattan_distance(a: usize, b: usize) -> i32 {
    let (fa, ra) = ((a % 8) as i32, (a / 8) as i32);
    let (fb, rb) = ((b % 8) as i32, (b / 8) as i32);
    (fa - fb).abs() + (ra - rb).abs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::START_FEN;

    fn eval(fen: &str) -> i32 {
        evaluate(&Board::from_fen(fen).unwrap())
    }

    #[test]
    fn start_position_is_balanced() {
        assert_eq!(eval(START_FEN), 0);
    }

    #[test]
    fn evaluation_is_symmetric() {
        // The same position with colours swapped and side to move flipped
        // must score the same for the side to move.
        let white = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
        let black = "rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 4 4";
        assert_eq!(eval(white), eval(black));
    }

    #[test]
    fn extra_queen_is_winning() {
        assert!(eval("4k3/8/8/8/8/8/8/3QK3 w - - 0 1") > 800);
        assert!(eval("4k3/8/8/8/8/8/8/3QK3 b - - 0 1") < -800);
    }

    #[test]
    fn advanced_passed_pawn_is_worth_more() {
        let far = eval("4k3/8/8/8/8/8/P7/4K3 w - - 0 1");
        let near = eval("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        assert!(near > far + 100, "near {near} far {far}");
    }
}
