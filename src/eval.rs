//! Static evaluation, in centipawns from the side to move's point of view.
//!
//! Each term has a middlegame (MG) and an endgame (EG) value. They're blended by
//! game phase (how much non-pawn material is left), so for example the king is
//! told to hide in the middlegame and to centralise in the endgame.
//!
//! Every number below is a tuning knob, tagged with where its value came from
//! (`origin:`, see docs/ORIGINS.md). Piece-square tables are written from
//! White's point of view with rank 8 at the top, exactly as the board looks;
//! Black uses the same tables mirrored.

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
// Tuning parameters
// ---------------------------------------------------------------------------

/// Indexed by `PieceType::index()`: pawn, knight, bishop, rook, queen, king.
///
/// origin: copied (MG) — Chess Programming Wiki, "Simplified Evaluation
/// Function" (Tomasz Michniewski): N 320, B 330, R 500, Q 900 there; the queen
/// was raised to 950 here. The pawn's 100 defines the centipawn.
/// origin: guess (EG) — no source recognised.
const MATERIAL_MG: [i32; 6] = [100, 320, 330, 500, 950, 0];
const MATERIAL_EG: [i32; 6] = [120, 300, 320, 550, 1000, 0];

/// How much each piece counts towards "middlegame-ness". 24 = full middlegame.
///
/// origin: copied — the usual phase scheme (N 1, B 1, R 2, Q 4, total 24),
/// from Fruit and used by PeSTO and many engines since. MAX_PHASE is derived:
/// 8 minor pieces·1 + 4 rooks·2 + 2 queens·4 = 24.
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32 = 24;

/// origin: guess — no source recognised.
const BISHOP_PAIR_MG: i32 = 30;
const BISHOP_PAIR_EG: i32 = 50;

/// Passed pawn bonus by relative rank (index 1 = 2nd rank, 6 = 7th rank).
/// origin: guess — no source recognised.
const PASSED_PAWN_MG: [i32; 8] = [0, 0, 5, 10, 20, 35, 60, 0];
const PASSED_PAWN_EG: [i32; 8] = [0, 10, 15, 25, 45, 75, 120, 0];

/// Applied to every pawn on a file that has more than one pawn of its color.
/// origin: guess — no source recognised.
const DOUBLED_PAWN_MG: i32 = -10;
const DOUBLED_PAWN_EG: i32 = -20;

/// Applied to a pawn with no friendly pawns on either neighbouring file.
/// origin: guess — no source recognised.
const ISOLATED_PAWN_MG: i32 = -10;
const ISOLATED_PAWN_EG: i32 = -15;

/// Rook on a file with no pawns at all / no pawns of its own color.
/// origin: guess — no source recognised.
const ROOK_OPEN_FILE_MG: i32 = 25;
const ROOK_OPEN_FILE_EG: i32 = 10;
const ROOK_SEMI_OPEN_FILE_MG: i32 = 12;
const ROOK_SEMI_OPEN_FILE_EG: i32 = 6;

/// "Mop-up" for pawnless endings where one side is clearly winning (e.g. KR vs K):
/// push the losing king to the edge and bring the winning king closer.
///
/// origin: copied (idea and the `14 - distance` form) — Chess Programming
/// Wiki, "Mop-up Evaluation", which uses weights 4.7 and 1.6. 14 is derived:
/// the largest Manhattan distance on the board.
/// origin: guess (the 400, 10 and 4 here).
const MOP_UP_MIN_ADVANTAGE: i32 = 400;
const MOP_UP_EDGE_WEIGHT: i32 = 10;
const MOP_UP_KING_PROXIMITY_WEIGHT: i32 = 4;

// Piece-square tables.
// origin: copied — every table except PAWN_EG is from the Chess Programming
// Wiki, "Simplified Evaluation Function" (Tomasz Michniewski), value for value.
// PAWN_EG: origin: guess — no source recognised.

#[rustfmt::skip]
const PAWN_MG: [i32; 64] = [
     0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
     5,   5,  10,  25,  25,  10,   5,   5,
     0,   0,   0,  20,  20,   0,   0,   0,
     5,  -5, -10,   0,   0, -10,  -5,   5,
     5,  10,  10, -20, -20,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const PAWN_EG: [i32; 64] = [
     0,   0,   0,   0,   0,   0,   0,   0,
    40,  40,  40,  40,  40,  40,  40,  40,
    25,  25,  25,  25,  25,  25,  25,  25,
    15,  15,  15,  15,  15,  15,  15,  15,
     5,   5,   5,   5,   5,   5,   5,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
     0,   0,   0,   0,   0,   0,   0,   0,
     0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const KNIGHT: [i32; 64] = [
   -50, -40, -30, -30, -30, -30, -40, -50,
   -40, -20,   0,   0,   0,   0, -20, -40,
   -30,   0,  10,  15,  15,  10,   0, -30,
   -30,   5,  15,  20,  20,  15,   5, -30,
   -30,   0,  15,  20,  20,  15,   0, -30,
   -30,   5,  10,  15,  15,  10,   5, -30,
   -40, -20,   0,   5,   5,   0, -20, -40,
   -50, -40, -30, -30, -30, -30, -40, -50,
];

#[rustfmt::skip]
const BISHOP: [i32; 64] = [
   -20, -10, -10, -10, -10, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,  10,  10,   5,   0, -10,
   -10,   5,   5,  10,  10,   5,   5, -10,
   -10,   0,  10,  10,  10,  10,   0, -10,
   -10,  10,  10,  10,  10,  10,  10, -10,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -20, -10, -10, -10, -10, -10, -10, -20,
];

#[rustfmt::skip]
const ROOK: [i32; 64] = [
     0,   0,   0,   0,   0,   0,   0,   0,
     5,  10,  10,  10,  10,  10,  10,   5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   5,   5,   0,   0,   0,
];

#[rustfmt::skip]
const QUEEN: [i32; 64] = [
   -20, -10, -10,  -5,  -5, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
    -5,   0,   5,   5,   5,   5,   0,  -5,
     0,   0,   5,   5,   5,   5,   0,  -5,
   -10,   5,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   0,   0,   0,   0, -10,
   -20, -10, -10,  -5,  -5, -10, -10, -20,
];

#[rustfmt::skip]
const KING_MG: [i32; 64] = [
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -20, -30, -30, -40, -40, -30, -30, -20,
   -10, -20, -20, -20, -20, -20, -20, -10,
    20,  20,   0,   0,   0,   0,  20,  20,
    20,  30,  10,   0,   0,  10,  30,  20,
];

#[rustfmt::skip]
const KING_EG: [i32; 64] = [
   -50, -40, -30, -20, -20, -30, -40, -50,
   -30, -20, -10,   0,   0, -10, -20, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -30,   0,   0,   0,   0, -30, -30,
   -50, -30, -30, -30, -30, -30, -30, -50,
];

/// Knights, bishops, rooks and queens share one table between both phases.
/// Split them into separate MG/EG tables here if you want to tune them apart.
const PST_MG: [&[i32; 64]; 6] = [&PAWN_MG, &KNIGHT, &BISHOP, &ROOK, &QUEEN, &KING_MG];
const PST_EG: [&[i32; 64]; 6] = [&PAWN_EG, &KNIGHT, &BISHOP, &ROOK, &QUEEN, &KING_EG];

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// Running middlegame/endgame totals for each side, indexed by `Color::index()`.
#[derive(Default)]
struct Totals {
    mg: [i32; 2],
    eg: [i32; 2],
}

impl Totals {
    fn add(&mut self, color: Color, mg: i32, eg: i32) {
        self.mg[color.index()] += mg;
        self.eg[color.index()] += eg;
    }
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

pub fn evaluate(board: &Board) -> i32 {
    let mut totals = Totals::default();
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
        totals.add(
            piece.color,
            MATERIAL_MG[kind] + PST_MG[kind][t],
            MATERIAL_EG[kind] + PST_EG[kind][t],
        );
        lab!(eval_term(
            "material",
            Some(square),
            piece.color,
            MATERIAL_MG[kind],
            MATERIAL_EG[kind]
        ));
        lab!(eval_term(
            "piece-square",
            Some(square),
            piece.color,
            PST_MG[kind][t],
            PST_EG[kind][t]
        ));
        phase += PHASE_WEIGHT[kind];

        match piece.kind {
            PieceType::Pawn => evaluate_pawn(board, square, piece.color, &pawn_files, &mut totals),
            PieceType::Rook => evaluate_rook(square, piece.color, &pawn_files, &mut totals),
            PieceType::Bishop => bishops[piece.color.index()] += 1,
            _ => {}
        }
    }

    for color in [Color::White, Color::Black] {
        if bishops[color.index()] >= 2 {
            totals.add(color, BISHOP_PAIR_MG, BISHOP_PAIR_EG);
            lab!(eval_term(
                "bishop pair",
                None,
                color,
                BISHOP_PAIR_MG,
                BISHOP_PAIR_EG
            ));
        }
    }

    let phase = phase.min(MAX_PHASE);
    let mg = totals.mg[0] - totals.mg[1];
    let eg = totals.eg[0] - totals.eg[1];
    let mut score = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;

    lab!(eval_blend(phase, mg, eg, score));

    let no_pawns = pawn_files.iter().flatten().all(|&n| n == 0);
    if no_pawns {
        score += mop_up(board, score);
        lab!(eval_mop_up(score));
    }

    match board.side {
        Color::White => score,
        Color::Black => -score,
    }
}

fn evaluate_pawn(
    board: &Board,
    square: usize,
    color: Color,
    pawn_files: &PawnFiles,
    totals: &mut Totals,
) {
    let file = square % 8;
    let own = &pawn_files[color.index()];
    let neighbour_files = file.saturating_sub(1)..=(file + 1).min(7);

    if own[file] > 1 {
        totals.add(color, DOUBLED_PAWN_MG, DOUBLED_PAWN_EG);
        lab!(eval_term(
            "doubled pawn",
            Some(square),
            color,
            DOUBLED_PAWN_MG,
            DOUBLED_PAWN_EG
        ));
    }
    if neighbour_files.clone().all(|f| f == file || own[f] == 0) {
        totals.add(color, ISOLATED_PAWN_MG, ISOLATED_PAWN_EG);
        lab!(eval_term(
            "isolated pawn",
            Some(square),
            color,
            ISOLATED_PAWN_MG,
            ISOLATED_PAWN_EG
        ));
    }
    if is_passed(board, square, color) {
        let rank = relative_rank(square, color);
        totals.add(color, PASSED_PAWN_MG[rank], PASSED_PAWN_EG[rank]);
        lab!(eval_term(
            "passed pawn",
            Some(square),
            color,
            PASSED_PAWN_MG[rank],
            PASSED_PAWN_EG[rank]
        ));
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

fn evaluate_rook(square: usize, color: Color, pawn_files: &PawnFiles, totals: &mut Totals) {
    let file = square % 8;
    let own = pawn_files[color.index()][file];
    let enemy = pawn_files[color.opposite().index()][file];
    if own == 0 && enemy == 0 {
        totals.add(color, ROOK_OPEN_FILE_MG, ROOK_OPEN_FILE_EG);
        lab!(eval_term(
            "rook on open file",
            Some(square),
            color,
            ROOK_OPEN_FILE_MG,
            ROOK_OPEN_FILE_EG
        ));
    } else if own == 0 {
        totals.add(color, ROOK_SEMI_OPEN_FILE_MG, ROOK_SEMI_OPEN_FILE_EG);
        lab!(eval_term(
            "rook on semi-open file",
            Some(square),
            color,
            ROOK_SEMI_OPEN_FILE_MG,
            ROOK_SEMI_OPEN_FILE_EG
        ));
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
