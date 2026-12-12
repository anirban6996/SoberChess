//! Static evaluation, in centipawns from the side to move's point of view.
//! Used when no NNUE network is loaded (see nnue.rs).
//!
//! The evaluation looks for features it knows ("rook on an open file", "pawn
//! attacks a knight") and adds up a weight for each. Every weight has a
//! middlegame (MG) and an endgame (EG) value. They're blended by game phase
//! (how much non-pawn material is left), so for example the king is told to
//! hide in the middlegame and to centralise in the endgame.
//!
//! This file decides *what* to look at. *How much* each feature is worth is in
//! src/weights.rs, learned from our own games by `sober-chess tune` (tune.rs).
//! That works because the evaluation is a plain sum of weights:
//! `evaluate_terms` only reports which weights a position uses, and how often.

use crate::bitboard::{
    bishop_attacks, bit, file_mask, queen_attacks, rook_attacks, row_mask, squares, Bitboard,
    KING_ATTACKS, KNIGHT_ATTACKS,
};
use crate::board::Board;
use crate::piece::{Color, PieceType};

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// A weight's middlegame and endgame value, in centipawns.
pub type Pair = [i32; 2];

/// Defines where each group of weights starts in `WEIGHTS`, one group after
/// another, and `LAYOUT`, which lists the groups for the tuner.
macro_rules! layout {
    ($($(#[$doc:meta])* $name:ident: $len:expr;)*) => {
        layout!(@offsets 0; $($(#[$doc])* $name: $len;)*);
        /// Every group as (name, start, length).
        pub const LAYOUT: &[(&str, usize, usize)] = &[$((stringify!($name), $name, $len)),*];
    };
    (@offsets $start:expr; $(#[$doc:meta])* $name:ident: $len:expr; $($rest:tt)*) => {
        $(#[$doc])* pub const $name: usize = $start;
        layout!(@offsets $name + $len; $($rest)*);
    };
    (@offsets $start:expr;) => {
        pub const NUM_WEIGHTS: usize = $start;
    };
}

// "Kind" is `PieceType::index()`: pawn, knight, bishop, rook, queen, king.
// "Rank" is counted from the piece's own side: 0 is its back rank.
layout! {
    /// `[kind]`
    MATERIAL: 6;
    /// `[kind][square]`, laid out for White with rank 8 first, exactly as the
    /// board looks. Black uses the same tables mirrored.
    PIECE_SQUARE: 6 * 64;
    /// For the side to move: having the move is worth something.
    TEMPO: 1;
    BISHOP_PAIR: 1;

    /// Squares a piece can go to that aren't attacked by an enemy pawn or
    /// occupied by its own pawns or king. `[number of squares]`: a knight
    /// reaches at most 8, a bishop 13, a rook 14, a queen 27.
    MOBILITY_KNIGHT: 9;
    MOBILITY_BISHOP: 14;
    MOBILITY_ROOK: 15;
    MOBILITY_QUEEN: 28;

    /// A pawn with another of its own pawns further up the same file.
    DOUBLED_PAWN: 1;
    /// No own pawns on the neighbouring files.
    ISOLATED_PAWN: 1;
    /// Can't be defended by a pawn if it advances, and an enemy pawn is
    /// waiting to take it there.
    BACKWARD_PAWN: 1;
    /// `[rank]`: with an own pawn right beside it.
    PHALANX_PAWN: 8;
    /// `[rank]`: defended by an own pawn.
    DEFENDED_PAWN: 8;
    /// `[rank]`: no enemy pawn can stop it any more.
    PASSED_PAWN: 8;
    /// `[rank]`: passed, and the square in front is empty and not attacked.
    PASSED_CAN_ADVANCE: 8;
    /// `[king steps]` from each king to the square in front of a passed pawn
    /// that is past the middle of the board.
    PASSED_OWN_KING: 8;
    PASSED_ENEMY_KING: 8;

    /// On a file without any pawns / without own pawns.
    ROOK_OPEN_FILE: 1;
    ROOK_SEMI_OPEN_FILE: 1;
    /// Own pawns on the same colour squares as a bishop, each.
    BISHOP_OWN_PAWNS: 1;
    /// `[knight, bishop]` in the enemy half, defended by a pawn, where no
    /// enemy pawn can ever attack it.
    OUTPOST: 2;

    /// `[attacker kind][victim kind]`: pawn, knight, bishop or rook attacking
    /// an enemy piece (not the king).
    THREAT: 4 * 5;
    /// `[victim kind]`: attacked, and not defended by anything.
    HANGING: 5;

    /// How many of our pieces (up to 4) aim at the squares around the enemy
    /// king, and how many times those squares are attacked (up to 8). Tables,
    /// because king attacks don't add up evenly: one attacker is harmless,
    /// three are not. The second pair is for when we still have a queen.
    KING_ATTACKERS: 5;
    KING_HITS: 9;
    KING_ATTACKERS_WITH_QUEEN: 5;
    KING_HITS_WITH_QUEEN: 9;
    /// `[knight, bishop, rook, queen]`: squares from which it could give check
    /// without being taken.
    SAFE_CHECK: 4;
    /// `[own file, neighbouring file][rank]`: the rearmost own pawn in front
    /// of (or beside) the king, rank 0 if there is none.
    KING_SHELTER: 2 * 8;
    /// The same for the nearest enemy pawn coming at the king.
    KING_STORM: 2 * 8;
}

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

/// The last entries of the king-attack tables.
/// origin: guess — more than this is rare, so it shares the last entry.
const MAX_KING_ATTACKERS: usize = 4;
const MAX_KING_HITS: usize = 8;

/// A passed pawn's distance to the kings matters from this rank on.
/// origin: guess — the first rank past the middle is 4 (the 5th rank).
const PASSED_KING_RANK: usize = 3;

/// "Mop-up" for pawnless endings where one side is clearly winning (e.g. KR vs K):
/// push the losing king to the edge and bring the winning king closer.
/// Not tuned: it isn't a sum of weights, and the tuner skips pawnless positions.
///
/// origin: copied (idea and the `14 - distance` form) — Chess Programming
/// Wiki, "Mop-up Evaluation", which uses weights 4.7 and 1.6. 14 is derived:
/// the largest Manhattan distance on the board.
/// origin: guess (the 400, 10 and 4 here).
const MOP_UP_MIN_ADVANTAGE: i32 = 400;
const MOP_UP_EDGE_WEIGHT: i32 = 10;
const MOP_UP_KING_PROXIMITY_WEIGHT: i32 = 4;

// ---------------------------------------------------------------------------
// Sets of squares
// ---------------------------------------------------------------------------

/// Every light square (a8 is light).
/// origin: derived — alternating bits, flipped on every other row.
const LIGHT_SQUARES: Bitboard = 0xAA55_AA55_AA55_AA55;

/// The set moved one row toward `color`'s promotion rank.
fn forward(set: Bitboard, color: Color) -> Bitboard {
    match color {
        Color::White => set >> 8,
        Color::Black => set << 8,
    }
}

/// The set plus every square in front of it, up to the promotion rank.
fn fill_forward(mut set: Bitboard, color: Color) -> Bitboard {
    for rows in [8, 16, 32] {
        set |= match color {
            Color::White => set >> rows,
            Color::Black => set << rows,
        };
    }
    set
}

/// The set moved one file to each side.
fn sideways(set: Bitboard) -> Bitboard {
    (set & !file_mask(0)) >> 1 | (set & !file_mask(7)) << 1
}

/// Every square attacked by a set of pawns.
fn pawn_attacks(pawns: Bitboard, color: Color) -> Bitboard {
    sideways(forward(pawns, color))
}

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

/// How many moves a king needs between two squares on an empty board.
fn king_steps(a: usize, b: usize) -> usize {
    (a % 8).abs_diff(b % 8).max((a / 8).abs_diff(b / 8))
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// What the evaluation does with each term it finds in a position. The engine
/// adds up the weights (`Totals`); the tuner records which weights a position
/// uses, so it can re-score it for any weights without evaluating it again.
/// `evaluate_terms` is generic over this, so the engine's version compiles
/// to plain additions.
pub trait Terms {
    /// `color` scores weight number `index`, `count` times.
    fn add(&mut self, color: Color, index: usize, count: u32);
}

/// Running middlegame/endgame totals for each side, indexed by `Color::index()`.
#[derive(Default)]
struct Totals {
    mg: [i32; 2],
    eg: [i32; 2],
}

impl Terms for Totals {
    fn add(&mut self, color: Color, index: usize, count: u32) {
        let [mg, eg] = WEIGHTS[index];
        self.mg[color.index()] += mg * count as i32;
        self.eg[color.index()] += eg * count as i32;
    }
}

/// What one side attacks, collected once and used by several terms.
#[derive(Default)]
struct Attacks {
    /// By the kind of the attacking piece.
    by: [Bitboard; 6],
    all: Bitboard,
    /// Pieces aiming at the squares around the enemy king, and how many of
    /// those squares each attacks, added up.
    king_attackers: usize,
    king_hits: usize,
}

/// What the tapered blend and mop-up need besides the terms.
pub struct Shape {
    /// 0 (bare kings and pawns) to `MAX_PHASE` (all pieces on the board).
    pub phase: i32,
    pub no_pawns: bool,
}

pub fn evaluate(board: &Board) -> i32 {
    let mut totals = Totals::default();
    let shape = evaluate_terms(board, &mut totals);

    let phase = shape.phase;
    let mg = totals.mg[0] - totals.mg[1];
    let eg = totals.eg[0] - totals.eg[1];
    let mut score = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
    if shape.no_pawns {
        score += mop_up(board, score);
    }
    match board.side {
        Color::White => score,
        Color::Black => -score,
    }
}

/// Finds every term in the position and passes it to `terms`.
pub fn evaluate_terms<T: Terms>(board: &Board, terms: &mut T) -> Shape {
    const SIDES: [Color; 2] = [Color::White, Color::Black];
    terms.add(board.side, TEMPO, 1);

    // The terms below compare both sides' attacks, so collect those first.
    let attacks = SIDES.map(|color| evaluate_pieces(board, color, terms));
    for color in SIDES {
        let own = &attacks[color.index()];
        let enemy = &attacks[color.opposite().index()];
        evaluate_pawns(board, color, enemy, terms);
        evaluate_threats(board, color, own, enemy, terms);
        evaluate_king_attack(board, color, own, enemy, terms);
        evaluate_king_cover(board, color, terms);
    }

    let count = |kind: PieceType| {
        let [white, black] = SIDES.map(|color| board.pieces_of(kind, color));
        (white | black).count_ones() as i32
    };
    let phase: i32 = [
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ]
    .iter()
    .map(|&kind| count(kind) * PHASE_WEIGHT[kind.index()])
    .sum();
    Shape {
        phase: phase.min(MAX_PHASE),
        no_pawns: count(PieceType::Pawn) == 0,
    }
}

/// Material, piece-square, mobility and the terms for single pieces. Returns
/// what the pieces attack.
fn evaluate_pieces<T: Terms>(board: &Board, color: Color, terms: &mut T) -> Attacks {
    let enemy = color.opposite();
    let occupied = board.occupied();
    let own_pawns = board.pieces_of(PieceType::Pawn, color);
    let own_king = board.pieces_of(PieceType::King, color);
    let enemy_pawns = board.pieces_of(PieceType::Pawn, enemy);
    let enemy_pawn_attacks = pawn_attacks(enemy_pawns, enemy);
    let mobility_area = !(own_pawns | own_king | enemy_pawn_attacks);
    let enemy_king_zone = board
        .king_square(enemy)
        .map_or(0, |king| KING_ATTACKS[king] | bit(king));
    // Where no enemy pawn can attack, now or after advancing.
    let safe_from_pawns = !fill_forward(enemy_pawn_attacks, enemy);

    let mut attacks = Attacks::default();
    attacks.by[PieceType::Pawn.index()] = pawn_attacks(own_pawns, color);

    for kind in [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ] {
        let k = kind.index();
        for square in squares(board.pieces_of(kind, color)) {
            terms.add(color, MATERIAL + k, 1);
            terms.add(color, PIECE_SQUARE + k * 64 + table_index(square, color), 1);

            let (reach, mobility) = match kind {
                PieceType::Pawn => continue, // attacks are known already
                PieceType::King => {
                    attacks.by[k] |= KING_ATTACKS[square];
                    continue;
                }
                PieceType::Knight => (KNIGHT_ATTACKS[square], MOBILITY_KNIGHT),
                PieceType::Bishop => (bishop_attacks(square, occupied), MOBILITY_BISHOP),
                PieceType::Rook => (rook_attacks(square, occupied), MOBILITY_ROOK),
                PieceType::Queen => (queen_attacks(square, occupied), MOBILITY_QUEEN),
            };
            attacks.by[k] |= reach;
            let moves = (reach & mobility_area).count_ones() as usize;
            terms.add(color, mobility + moves, 1);
            let hits = (reach & enemy_king_zone).count_ones() as usize;
            if hits > 0 {
                attacks.king_attackers += 1;
                attacks.king_hits += hits;
            }

            match kind {
                PieceType::Knight | PieceType::Bishop => {
                    let defended = attacks.by[PieceType::Pawn.index()] & bit(square) != 0;
                    // The enemy half, without its last two ranks.
                    let advanced = (4..=5).contains(&relative_rank(square, color));
                    if advanced && defended && safe_from_pawns & bit(square) != 0 {
                        terms.add(color, OUTPOST + k - PieceType::Knight.index(), 1);
                    }
                    if kind == PieceType::Bishop {
                        let same_colour = if LIGHT_SQUARES & bit(square) != 0 {
                            LIGHT_SQUARES
                        } else {
                            !LIGHT_SQUARES
                        };
                        let pawns = (own_pawns & same_colour).count_ones();
                        terms.add(color, BISHOP_OWN_PAWNS, pawns);
                    }
                }
                PieceType::Rook => {
                    let file = file_mask(square % 8);
                    if (own_pawns | enemy_pawns) & file == 0 {
                        terms.add(color, ROOK_OPEN_FILE, 1);
                    } else if own_pawns & file == 0 {
                        terms.add(color, ROOK_SEMI_OPEN_FILE, 1);
                    }
                }
                _ => {}
            }
        }
    }
    if board.pieces_of(PieceType::Bishop, color).count_ones() >= 2 {
        terms.add(color, BISHOP_PAIR, 1);
    }
    attacks.all = attacks.by.iter().fold(0, |set, by| set | by);
    attacks
}

fn evaluate_pawns<T: Terms>(board: &Board, color: Color, enemy_attacks: &Attacks, terms: &mut T) {
    let enemy = color.opposite();
    let own = board.pieces_of(PieceType::Pawn, color);
    let theirs = board.pieces_of(PieceType::Pawn, enemy);
    let attacked = pawn_attacks(own, color);

    // Squares in front of any of our pawns, seen from the other end.
    let behind_own = fill_forward(forward(own, enemy), enemy);
    terms.add(color, DOUBLED_PAWN, (own & behind_own).count_ones());

    let files = fill_forward(fill_forward(own, color), enemy);
    let isolated = own & !sideways(files);
    terms.add(color, ISOLATED_PAWN, isolated.count_ones());

    // The square in front is out of reach for our own pawns, now and later,
    // and covered by an enemy pawn.
    let exposed = pawn_attacks(theirs, enemy) & !fill_forward(attacked, color);
    let backward = forward(own, color) & exposed & !forward(isolated, color);
    terms.add(color, BACKWARD_PAWN, backward.count_ones());

    for square in squares(own & sideways(own)) {
        terms.add(color, PHALANX_PAWN + relative_rank(square, color), 1);
    }
    for square in squares(own & attacked) {
        terms.add(color, DEFENDED_PAWN + relative_rank(square, color), 1);
    }

    // An enemy pawn stops ours if it's ahead on the same file or on a
    // neighbouring one: every square it passes or attacks on its way down.
    let stopped = fill_forward(forward(theirs, enemy) | pawn_attacks(theirs, enemy), enemy);
    for square in squares(own & !stopped) {
        let rank = relative_rank(square, color);
        terms.add(color, PASSED_PAWN + rank, 1);
        let next = forward(bit(square), color);
        if next & (board.occupied() | enemy_attacks.all) == 0 {
            terms.add(color, PASSED_CAN_ADVANCE + rank, 1);
        }
        if rank >= PASSED_KING_RANK {
            let next = next.trailing_zeros() as usize;
            for (side, weight) in [(color, PASSED_OWN_KING), (enemy, PASSED_ENEMY_KING)] {
                if let Some(king) = board.king_square(side) {
                    terms.add(color, weight + king_steps(king, next), 1);
                }
            }
        }
    }
}

fn evaluate_threats<T: Terms>(
    board: &Board,
    color: Color,
    own: &Attacks,
    enemy: &Attacks,
    terms: &mut T,
) {
    for victim in [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ] {
        let v = victim.index();
        let targets = board.pieces_of(victim, color.opposite());
        for (attacker, attacked) in own.by.iter().enumerate().take(4) {
            let hit = (attacked & targets).count_ones();
            terms.add(color, THREAT + attacker * 5 + v, hit);
        }
        let hanging = own.all & targets & !enemy.all;
        terms.add(color, HANGING + v, hanging.count_ones());
    }
}

/// Our attack on the enemy king.
fn evaluate_king_attack<T: Terms>(
    board: &Board,
    color: Color,
    own: &Attacks,
    enemy: &Attacks,
    terms: &mut T,
) {
    let Some(king) = board.king_square(color.opposite()) else {
        return;
    };
    if own.king_attackers > 0 {
        let (attackers, hits) = if board.pieces_of(PieceType::Queen, color) != 0 {
            (KING_ATTACKERS_WITH_QUEEN, KING_HITS_WITH_QUEEN)
        } else {
            (KING_ATTACKERS, KING_HITS)
        };
        terms.add(
            color,
            attackers + own.king_attackers.min(MAX_KING_ATTACKERS),
            1,
        );
        terms.add(color, hits + own.king_hits.min(MAX_KING_HITS), 1);
    }

    let occupied = board.occupied();
    let lines = rook_attacks(king, occupied);
    let diagonals = bishop_attacks(king, occupied);
    let safe = !(board.colors[color.index()] | enemy.all);
    for (i, (kind, from)) in [
        (PieceType::Knight, KNIGHT_ATTACKS[king]),
        (PieceType::Bishop, diagonals),
        (PieceType::Rook, lines),
        (PieceType::Queen, lines | diagonals),
    ]
    .into_iter()
    .enumerate()
    {
        let checks = own.by[kind.index()] & from & safe;
        terms.add(color, SAFE_CHECK + i, checks.count_ones());
    }
}

/// The pawns in front of our own king: ours shelter it, theirs attack it.
fn evaluate_king_cover<T: Terms>(board: &Board, color: Color, terms: &mut T) {
    let Some(king) = board.king_square(color) else {
        return;
    };
    // The king's row and every row in front of it.
    let ahead = fill_forward(row_mask(king / 8), color);
    let own = board.pieces_of(PieceType::Pawn, color) & ahead;
    let theirs = board.pieces_of(PieceType::Pawn, color.opposite()) & ahead;
    let king_file = king % 8;
    for file in king_file.saturating_sub(1)..=(king_file + 1).min(7) {
        let neighbour = usize::from(file != king_file);
        for (pawns, weight) in [(own, KING_SHELTER), (theirs, KING_STORM)] {
            let on_file = pawns & file_mask(file);
            // The one closest to our back rank. White's is the highest bit.
            let nearest = match color {
                _ if on_file == 0 => None,
                Color::White => Some(63 - on_file.leading_zeros() as usize),
                Color::Black => Some(on_file.trailing_zeros() as usize),
            };
            let rank = nearest.map_or(0, |square| relative_rank(square, color));
            terms.add(color, weight + neighbour * 8 + rank, 1);
        }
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

    /// Counts how often each side uses each weight.
    struct Counts([[u32; NUM_WEIGHTS]; 2]);

    impl Terms for Counts {
        fn add(&mut self, color: Color, index: usize, count: u32) {
            self.0[color.index()][index] += count;
        }
    }

    fn counts(fen: &str) -> [[u32; NUM_WEIGHTS]; 2] {
        let mut counts = Counts([[0; NUM_WEIGHTS]; 2]);
        evaluate_terms(&Board::from_fen(fen).unwrap(), &mut counts);
        counts.0
    }

    /// The same position with the colours swapped and the board turned over.
    fn mirrored(fen: &str) -> String {
        let fields: Vec<&str> = fen.split(' ').collect();
        let swap = |text: &str| -> String {
            text.chars()
                .map(|c| match c.is_ascii_uppercase() {
                    true => c.to_ascii_lowercase(),
                    false => c.to_ascii_uppercase(),
                })
                .collect()
        };
        let rows: Vec<String> = fields[0].split('/').rev().map(swap).collect();
        let side = if fields[1] == "w" { "b" } else { "w" };
        format!("{} {side} - - 0 1", rows.join("/"))
    }

    #[test]
    fn start_position_is_balanced() {
        // Both sides are equal, so only having the move counts.
        assert_eq!(eval(START_FEN), WEIGHTS[TEMPO][0]);
    }

    #[test]
    fn evaluation_is_symmetric() {
        // The mirrored position must score the same for the side to move, and
        // each side must use exactly the weights the other one did.
        for fen in [
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 1",
            "6k1/5ppp/3P4/8/2n5/5N2/5PPP/3R2K1 b - - 0 1",
        ] {
            let mirror = mirrored(fen);
            assert_eq!(eval(fen), eval(&mirror), "{fen}");
            let ([white, black], [m_white, m_black]) = (counts(fen), counts(&mirror));
            assert!(white == m_black && black == m_white, "{fen}");
        }
    }

    #[test]
    fn pawn_structure() {
        // White: a2 alone; c4 and d4 side by side; f2 and f3 doubled, with no
        // neighbours. Black: c7 and d6, where c7 defends d6.
        let [white, black] = counts("4k3/2p5/3p4/8/2PP4/5P2/P4P2/4K3 w - - 0 1");
        assert_eq!(white[ISOLATED_PAWN], 3);
        assert_eq!(white[DOUBLED_PAWN], 1);
        assert_eq!(white[PHALANX_PAWN + 3], 2);
        assert_eq!(black[DEFENDED_PAWN + 2], 1);
        // Passed: a2, f2, f3. Both c4 and d4 face a black pawn.
        let passed: u32 = white[PASSED_PAWN..PASSED_PAWN + 8].iter().sum();
        assert_eq!(passed, 3);
        assert_eq!(black[PASSED_PAWN..PASSED_PAWN + 8], [0; 8]);

        // d3 is behind its neighbour on e4, and c5 covers d4.
        let [white, _] = counts("4k3/8/8/2p5/4P3/3P4/8/4K3 w - - 0 1");
        assert_eq!(white[BACKWARD_PAWN], 1);
        // With a pawn on c2 it can be defended there.
        let [white, _] = counts("4k3/8/8/2p5/4P3/3P4/2P5/4K3 w - - 0 1");
        assert_eq!(white[BACKWARD_PAWN], 0);
    }

    #[test]
    fn piece_terms() {
        // The knight on d5 is defended by e4, and no black pawn can reach it.
        // The rook has the open a-file; the d-pawns are all gone.
        let fen = "4k3/5ppp/8/3N4/4P3/8/5PPP/R3K3 w - - 0 1";
        let [white, _] = counts(fen);
        assert_eq!(white[OUTPOST], 1);
        assert_eq!(white[ROOK_OPEN_FILE], 1);
        // A black pawn on c7 could drive the knight away.
        let [white, _] = counts("4k3/2p2ppp/8/3N4/4P3/8/5PPP/R3K3 w - - 0 1");
        assert_eq!(white[OUTPOST], 0);

        // The pawn on d4 attacks the knight on e5, which nothing defends.
        let [white, black] = counts("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1");
        let knight = PieceType::Knight.index();
        assert_eq!(white[THREAT + knight], 1);
        assert_eq!(white[HANGING + knight], 1);
        assert_eq!(black[THREAT..THREAT + 20], [0; 20]);
    }

    #[test]
    fn king_terms() {
        // Queen and rook aim at the black king's corner.
        let [white, black] = counts("6k1/5ppp/8/7Q/8/6R1/8/6K1 w - - 0 1");
        assert_eq!(white[KING_ATTACKERS_WITH_QUEEN + 2], 1);
        assert_eq!(white[KING_ATTACKERS..KING_ATTACKERS + 5], [0; 5]);
        // Black's shelter: own pawns on rank 1 (its 2nd) on all three files;
        // White has none.
        assert_eq!(black[KING_SHELTER + 1], 1);
        assert_eq!(black[KING_SHELTER + 8 + 1], 2);
        assert_eq!(white[KING_SHELTER], 1);
        assert_eq!(white[KING_SHELTER + 8], 2);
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
