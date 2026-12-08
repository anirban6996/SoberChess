use crate::board::Board;
use crate::moves::{Move, MoveFlag};
use crate::piece::{Color, Piece, PieceType};

/// (file delta, row delta) pairs. Row 0 is rank 8, so +1 row moves toward White.
type Offset = (i32, i32);

const KNIGHT_OFFSETS: [Offset; 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_OFFSETS: [Offset; 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];
const ROOK_DIRECTIONS: [Offset; 4] = [(0, -1), (0, 1), (1, 0), (-1, 0)];
const BISHOP_DIRECTIONS: [Offset; 4] = [(-1, -1), (1, 1), (-1, 1), (1, -1)];
const PROMOTION_PIECES: [PieceType; 4] = [
    PieceType::Queen,
    PieceType::Rook,
    PieceType::Bishop,
    PieceType::Knight,
];

/// Moves `square` by an offset, returning `None` if it would leave the board.
/// Working in file/row coordinates means rays can't wrap around board edges.
fn step(square: usize, (df, dr): Offset) -> Option<usize> {
    let file = (square % 8) as i32 + df;
    let row = (square / 8) as i32 + dr;
    if (0..8).contains(&file) && (0..8).contains(&row) {
        Some((row * 8 + file) as usize)
    } else {
        None
    }
}

/// Walks from `square` in `dir` and returns the first occupied square, if any.
fn first_piece_along(board: &Board, square: usize, dir: Offset) -> Option<Piece> {
    let mut current = square;
    while let Some(next) = step(current, dir) {
        if let Some(p) = board.grid[next] {
            return Some(p);
        }
        current = next;
    }
    None
}

pub fn is_square_attacked(board: &Board, square: usize, by: Color) -> bool {
    let is = |p: Option<Piece>, kinds: &[PieceType]| matches!(p, Some(p) if p.color == by && kinds.contains(&p.kind));

    let sliders = |dirs: &[Offset], kinds: &[PieceType]| {
        dirs.iter()
            .any(|&d| is(first_piece_along(board, square, d), kinds))
    };
    if sliders(&ROOK_DIRECTIONS, &[PieceType::Rook, PieceType::Queen])
        || sliders(&BISHOP_DIRECTIONS, &[PieceType::Bishop, PieceType::Queen])
    {
        return true;
    }

    let leapers = |offsets: &[Offset], kind: PieceType| {
        offsets
            .iter()
            .filter_map(|&o| step(square, o))
            .any(|t| is(board.grid[t], &[kind]))
    };
    if leapers(&KNIGHT_OFFSETS, PieceType::Knight) || leapers(&KING_OFFSETS, PieceType::King) {
        return true;
    }

    // An attacking pawn sits one row "behind" the target from its own point of view.
    let behind = -by.pawn_direction();
    leapers(&[(-1, behind), (1, behind)], PieceType::Pawn)
}

pub fn in_check(board: &Board, color: Color) -> bool {
    match board.king_square(color) {
        Some(sq) => is_square_attacked(board, sq, color.opposite()),
        None => false,
    }
}

fn add_pawn_move(from: usize, to: usize, color: Color, flag: MoveFlag, moves: &mut Vec<Move>) {
    let last_row = match color {
        Color::White => 0,
        Color::Black => 7,
    };
    if to / 8 == last_row {
        for kind in PROMOTION_PIECES {
            moves.push(Move::new(from, to, MoveFlag::Promotion(kind)));
        }
    } else {
        moves.push(Move::new(from, to, flag));
    }
}

fn generate_pawn_moves(board: &Board, from: usize, color: Color, moves: &mut Vec<Move>) {
    let dir = color.pawn_direction();
    let start_row = match color {
        Color::White => 6,
        Color::Black => 1,
    };

    if let Some(one) = step(from, (0, dir)).filter(|&s| board.grid[s].is_none()) {
        add_pawn_move(from, one, color, MoveFlag::Quiet, moves);
        if from / 8 == start_row {
            if let Some(two) = step(one, (0, dir)).filter(|&s| board.grid[s].is_none()) {
                moves.push(Move::new(from, two, MoveFlag::DoublePawnPush));
            }
        }
    }

    for df in [-1, 1] {
        let Some(target) = step(from, (df, dir)) else {
            continue;
        };
        match board.grid[target] {
            Some(p) if p.color != color => {
                add_pawn_move(from, target, color, MoveFlag::Capture, moves)
            }
            None if board.en_passant == Some(target) => {
                moves.push(Move::new(from, target, MoveFlag::EnPassant))
            }
            _ => {}
        }
    }
}

fn generate_sliding_moves(
    board: &Board,
    from: usize,
    color: Color,
    directions: &[Offset],
    moves: &mut Vec<Move>,
) {
    for &dir in directions {
        let mut current = from;
        while let Some(target) = step(current, dir) {
            match board.grid[target] {
                None => moves.push(Move::new(from, target, MoveFlag::Quiet)),
                Some(p) => {
                    if p.color != color {
                        moves.push(Move::new(from, target, MoveFlag::Capture));
                    }
                    break;
                }
            }
            current = target;
        }
    }
}

fn generate_step_moves(
    board: &Board,
    from: usize,
    color: Color,
    offsets: &[Offset],
    moves: &mut Vec<Move>,
) {
    for target in offsets.iter().filter_map(|&o| step(from, o)) {
        match board.grid[target] {
            None => moves.push(Move::new(from, target, MoveFlag::Quiet)),
            Some(p) if p.color != color => moves.push(Move::new(from, target, MoveFlag::Capture)),
            Some(_) => {}
        }
    }
}

struct CastleSpec {
    right: fn(&Board) -> bool,
    king_from: usize,
    king_to: usize,
    rook_from: usize,
    must_be_empty: &'static [usize],
    must_be_safe: &'static [usize],
    flag: MoveFlag,
}

const WHITE_CASTLES: [CastleSpec; 2] = [
    CastleSpec {
        right: |b| b.castling.white_kingside,
        king_from: 60,
        king_to: 62,
        rook_from: 63,
        must_be_empty: &[61, 62],
        must_be_safe: &[60, 61, 62],
        flag: MoveFlag::KingsideCastle,
    },
    CastleSpec {
        right: |b| b.castling.white_queenside,
        king_from: 60,
        king_to: 58,
        rook_from: 56,
        must_be_empty: &[57, 58, 59],
        must_be_safe: &[60, 59, 58],
        flag: MoveFlag::QueensideCastle,
    },
];

const BLACK_CASTLES: [CastleSpec; 2] = [
    CastleSpec {
        right: |b| b.castling.black_kingside,
        king_from: 4,
        king_to: 6,
        rook_from: 7,
        must_be_empty: &[5, 6],
        must_be_safe: &[4, 5, 6],
        flag: MoveFlag::KingsideCastle,
    },
    CastleSpec {
        right: |b| b.castling.black_queenside,
        king_from: 4,
        king_to: 2,
        rook_from: 0,
        must_be_empty: &[1, 2, 3],
        must_be_safe: &[4, 3, 2],
        flag: MoveFlag::QueensideCastle,
    },
];

fn generate_castling_moves(board: &Board, from: usize, color: Color, moves: &mut Vec<Move>) {
    let specs = match color {
        Color::White => &WHITE_CASTLES,
        Color::Black => &BLACK_CASTLES,
    };
    let enemy = color.opposite();
    for spec in specs {
        if from == spec.king_from
            && (spec.right)(board)
            && board.grid[spec.rook_from] == Some(Piece::new(PieceType::Rook, color))
            && spec.must_be_empty.iter().all(|&s| board.grid[s].is_none())
            && !spec
                .must_be_safe
                .iter()
                .any(|&s| is_square_attacked(board, s, enemy))
        {
            moves.push(Move::new(from, spec.king_to, spec.flag));
        }
    }
}

/// Every move the side to move could make, ignoring whether it leaves its own
/// king in check. The search filters those out after making the move.
pub fn generate_pseudo_legal_moves(board: &Board) -> Vec<Move> {
    let color = board.side;
    let mut moves = Vec::with_capacity(64);
    for (square, piece) in board.grid.iter().enumerate() {
        let Some(piece) = piece.filter(|p| p.color == color) else {
            continue;
        };
        match piece.kind {
            PieceType::Pawn => generate_pawn_moves(board, square, color, &mut moves),
            PieceType::Knight => {
                generate_step_moves(board, square, color, &KNIGHT_OFFSETS, &mut moves)
            }
            PieceType::Bishop => {
                generate_sliding_moves(board, square, color, &BISHOP_DIRECTIONS, &mut moves)
            }
            PieceType::Rook => {
                generate_sliding_moves(board, square, color, &ROOK_DIRECTIONS, &mut moves)
            }
            PieceType::Queen => {
                generate_sliding_moves(board, square, color, &ROOK_DIRECTIONS, &mut moves);
                generate_sliding_moves(board, square, color, &BISHOP_DIRECTIONS, &mut moves);
            }
            PieceType::King => {
                generate_step_moves(board, square, color, &KING_OFFSETS, &mut moves);
                generate_castling_moves(board, square, color, &mut moves);
            }
        }
    }
    moves
}

/// Plays `m` on a copy of `board`. Returns `None` if it leaves the mover in check.
pub fn try_move(board: &Board, m: Move) -> Option<Board> {
    let mut next = board.clone();
    next.make_move(m);
    (!in_check(&next, board.side)).then_some(next)
}

pub fn legal_moves(board: &Board) -> Vec<Move> {
    generate_pseudo_legal_moves(board)
        .into_iter()
        .filter(|&m| try_move(board, m).is_some())
        .collect()
}

/// The piece a move captures, if any (including en passant).
pub fn captured_piece(board: &Board, m: Move) -> Option<PieceType> {
    match m.flag {
        MoveFlag::EnPassant => Some(PieceType::Pawn),
        _ => board.grid[m.to].map(|p| p.kind),
    }
}

/// Captures and promotions: the moves quiescence search considers.
pub fn is_tactical(board: &Board, m: Move) -> bool {
    captured_piece(board, m).is_some() || matches!(m.flag, MoveFlag::Promotion(_))
}

/// Counts leaf nodes of the legal move tree; used to verify move generation.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut nodes = 0;
    for m in generate_pseudo_legal_moves(board) {
        if let Some(next) = try_move(board, m) {
            nodes += if depth == 1 {
                1
            } else {
                perft(&next, depth - 1)
            };
        }
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::START_FEN;

    // Reference counts from https://www.chessprogramming.org/Perft_Results
    fn check(fen: &str, expected: &[u64]) {
        let board = Board::from_fen(fen).unwrap();
        for (i, &count) in expected.iter().enumerate() {
            let depth = i as u32 + 1;
            assert_eq!(perft(&board, depth), count, "{fen} depth {depth}");
        }
    }

    /// Walks the move tree checking the incremental hash against a full recompute.
    fn assert_hash_consistent(board: &Board, depth: u32) {
        assert_eq!(board.hash, board.compute_hash(), "{}", board.to_fen());
        if depth == 0 {
            return;
        }
        for m in legal_moves(board) {
            let next = try_move(board, m).unwrap();
            assert_hash_consistent(&next, depth - 1);
        }
    }

    #[test]
    fn incremental_hash_matches_recompute() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ] {
            assert_hash_consistent(&Board::from_fen(fen).unwrap(), 3);
        }
    }

    #[test]
    fn perft_start_position() {
        check(START_FEN, &[20, 400, 8_902, 197_281]);
    }

    #[test]
    fn perft_kiwipete() {
        check(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &[48, 2_039, 97_862],
        );
    }

    #[test]
    fn perft_position_3() {
        check(
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            &[14, 191, 2_812, 43_238],
        );
    }

    #[test]
    fn perft_position_4() {
        check(
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            &[6, 264, 9_467],
        );
    }

    #[test]
    fn perft_position_5() {
        check(
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            &[44, 1_486, 62_379],
        );
    }

    #[test]
    fn promotion_replaces_pawn() {
        let mut board = Board::from_fen("8/P7/8/8/8/8/8/k6K w - - 0 1").unwrap();
        board.make_move(Move::new(8, 0, MoveFlag::Promotion(PieceType::Knight)));
        assert_eq!(
            board.grid[0],
            Some(Piece::new(PieceType::Knight, Color::White))
        );
    }

    #[test]
    fn capturing_a_rook_removes_castling_right() {
        let mut board = Board::from_fen("r3k3/8/8/8/8/8/8/R3K2R w KQq - 0 1").unwrap();
        board.make_move(Move::new(56, 0, MoveFlag::Capture));
        assert!(!board.castling.black_queenside);
        assert!(!board.castling.white_queenside);
        assert!(board.castling.white_kingside);
    }
}
