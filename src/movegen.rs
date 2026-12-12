use crate::bitboard::{
    bishop_attacks, bit, queen_attacks, rook_attacks, row_mask, squares, Bitboard, KING_ATTACKS,
    KNIGHT_ATTACKS, PAWN_ATTACKS,
};
use crate::board::Board;
use crate::moves::{Move, MoveFlag, MoveList};
use crate::piece::{Color, Piece, PieceType};

const PROMOTION_PIECES: [PieceType; 4] = [
    PieceType::Queen,
    PieceType::Rook,
    PieceType::Bishop,
    PieceType::Knight,
];

/// Every piece of color `by` that attacks `square`.
///
/// It works backwards: put an imaginary knight on `square`; the squares it
/// could jump to are exactly where an enemy knight would attack it from. The
/// same holds for every piece type, so each line is one table lookup (or one
/// ray walk for sliders) and one AND.
pub fn attackers(board: &Board, square: usize, by: Color) -> Bitboard {
    attackers_through(board, square, by, board.occupied())
}

/// Like `attackers`, but as if only the squares in `occupied` held pieces:
/// for static exchange evaluation, where pieces that already captured are
/// gone and the sliders behind them start to count ("x-rays").
fn attackers_through(board: &Board, square: usize, by: Color, occupied: Bitboard) -> Bitboard {
    let of = |kind| board.pieces_of(kind, by) & occupied;
    let rook_like = of(PieceType::Rook) | of(PieceType::Queen);
    let bishop_like = of(PieceType::Bishop) | of(PieceType::Queen);
    // A pawn of `by` attacks `square` if a pawn of the *other* color standing
    // on `square` would attack the pawn's square.
    let pawn_sources = PAWN_ATTACKS[by.opposite().index()][square];

    (KNIGHT_ATTACKS[square] & of(PieceType::Knight))
        | (KING_ATTACKS[square] & of(PieceType::King))
        | (pawn_sources & of(PieceType::Pawn))
        | (rook_attacks(square, occupied) & rook_like)
        | (bishop_attacks(square, occupied) & bishop_like)
}

pub fn is_square_attacked(board: &Board, square: usize, by: Color) -> bool {
    attackers(board, square, by) != 0
}

pub fn in_check(board: &Board, color: Color) -> bool {
    match board.king_square(color) {
        Some(sq) => is_square_attacked(board, sq, color.opposite()),
        None => false,
    }
}

fn add_pawn_move(from: usize, to: usize, color: Color, flag: MoveFlag, moves: &mut MoveList) {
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

fn generate_pawn_moves(board: &Board, color: Color, moves: &mut MoveList) {
    let empty = !board.occupied();
    let enemy = board.colors[color.opposite().index()];
    let start_row = row_mask(match color {
        Color::White => 6,
        Color::Black => 1,
    });
    let (forward, double_forward): (i32, i32) = match color {
        Color::White => (-8, -16),
        Color::Black => (8, 16),
    };

    for from in squares(board.pieces_of(PieceType::Pawn, color)) {
        let one = (from as i32 + forward) as usize;
        if empty & bit(one) != 0 {
            add_pawn_move(from, one, color, MoveFlag::Quiet, moves);
            let two = (from as i32 + double_forward) as usize;
            if start_row & bit(from) != 0 && empty & bit(two) != 0 {
                moves.push(Move::new(from, two, MoveFlag::DoublePawnPush));
            }
        }

        let attacks = PAWN_ATTACKS[color.index()][from];
        for to in squares(attacks & enemy) {
            add_pawn_move(from, to, color, MoveFlag::Capture, moves);
        }
        if let Some(ep) = board.en_passant {
            if attacks & bit(ep) != 0 {
                moves.push(Move::new(from, ep, MoveFlag::EnPassant));
            }
        }
    }
}

/// Adds a move from `from` to every square in `targets`, which must already
/// exclude squares holding the mover's own pieces.
fn add_moves(board: &Board, from: usize, targets: Bitboard, moves: &mut MoveList) {
    let enemy = board.colors[board.side.opposite().index()];
    for to in squares(targets) {
        let flag = if enemy & bit(to) != 0 {
            MoveFlag::Capture
        } else {
            MoveFlag::Quiet
        };
        moves.push(Move::new(from, to, flag));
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

fn generate_castling_moves(board: &Board, from: usize, color: Color, moves: &mut MoveList) {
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
///
/// Each piece type is one loop over a bitboard. A piece's moves are its attack
/// set minus the squares its own side occupies; whatever enemy piece is on a
/// target square makes that move a capture.
pub fn generate_pseudo_legal_moves(board: &Board) -> MoveList {
    let color = board.side;
    let own = board.colors[color.index()];
    let occupied = board.occupied();
    let mut moves = MoveList::new();

    generate_pawn_moves(board, color, &mut moves);

    type Attacks = fn(usize, Bitboard) -> Bitboard;
    let pieces: [(PieceType, Attacks); 5] = [
        (PieceType::Knight, |sq, _| KNIGHT_ATTACKS[sq]),
        (PieceType::Bishop, bishop_attacks),
        (PieceType::Rook, rook_attacks),
        (PieceType::Queen, queen_attacks),
        (PieceType::King, |sq, _| KING_ATTACKS[sq]),
    ];
    for (kind, attacks) in pieces {
        for from in squares(board.pieces_of(kind, color)) {
            add_moves(board, from, attacks(from, occupied) & !own, &mut moves);
        }
    }

    if let Some(king) = board.king_square(color) {
        generate_castling_moves(board, king, color, &mut moves);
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
        .iter()
        .copied()
        .filter(|&m| try_move(board, m).is_some())
        .collect()
}

/// The piece a move captures, if any (including en passant).
pub fn captured_piece(board: &Board, m: Move) -> Option<PieceType> {
    match m.flag {
        MoveFlag::EnPassant => Some(PieceType::Pawn),
        _ => board.grid[m.to()].map(|p| p.kind),
    }
}

/// Captures and promotions: the moves quiescence search considers.
pub fn is_tactical(board: &Board, m: Move) -> bool {
    captured_piece(board, m).is_some() || matches!(m.flag, MoveFlag::Promotion(_))
}

/// Static exchange evaluation: the material `m` wins (positive) or loses
/// (negative), in the units of `values`, if both sides keep recapturing on
/// `m.to()` with their least valuable attacker, and each side stops as soon as
/// recapturing would lose more. Ignores pins and checks, so it's an estimate.
///
/// The swap algorithm: walk the capture sequence forward, writing down what
/// each side would have if it stopped there (`gain`), then walk it backward,
/// letting each side choose between stopping and continuing.
/// origin: algorithm — the swap-list method.
pub fn see(board: &Board, m: Move, values: &[i32; 6]) -> i32 {
    let value = |kind: PieceType| values[kind.index()];
    let Some(mover) = board.grid[m.from()] else {
        return 0;
    };
    let mut occupied = board.occupied() & !bit(m.from());
    let mut gain = [0i32; 32];
    gain[0] = captured_piece(board, m).map_or(0, value);
    // The piece that ends up on `m.to()`, and could be captured next.
    let mut on_square = mover.kind;
    if let MoveFlag::Promotion(kind) = m.flag {
        gain[0] += value(kind) - value(PieceType::Pawn);
        on_square = kind;
    }
    if m.flag == MoveFlag::EnPassant {
        let victim = match mover.color {
            Color::White => m.to() + 8,
            Color::Black => m.to() - 8,
        };
        occupied &= !bit(victim);
    }

    let mut side = mover.color.opposite();
    let mut depth = 0;
    loop {
        let candidates = attackers_through(board, m.to(), side, occupied);
        // The least valuable attacker recaptures first.
        let Some((kind, square)) = [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
            PieceType::King,
        ]
        .into_iter()
        .find_map(|kind| {
            let set = candidates & board.pieces_of(kind, side);
            squares(set).next().map(|sq| (kind, sq))
        }) else {
            break;
        };
        // A king can't recapture into a square the other side still attacks.
        if kind == PieceType::King
            && attackers_through(board, m.to(), side.opposite(), occupied & !bit(square)) != 0
        {
            break;
        }
        depth += 1;
        if depth >= gain.len() {
            break;
        }
        // If this side captures, it wins the piece on the square, minus
        // whatever the other side had gained so far.
        gain[depth] = value(on_square) - gain[depth - 1];
        // Neither side would go on if both stopping and continuing lose.
        if (-gain[depth - 1]).max(gain[depth]) < 0 {
            break;
        }
        occupied &= !bit(square);
        on_square = kind;
        side = side.opposite();
    }
    while depth > 0 {
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
        depth -= 1;
    }
    gain[0]
}

/// `perft` with make/unmake on one board instead of a copy per move. Same
/// counts; compare their speed with `go perft` and `go perft-copy`.
pub fn perft_unmake(board: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mover = board.side;
    let mut nodes = 0;
    for &m in &generate_pseudo_legal_moves(board) {
        let undo = board.make(m);
        if !in_check(board, mover) {
            nodes += if depth == 1 {
                1
            } else {
                perft_unmake(board, depth - 1)
            };
        }
        board.unmake(m, undo);
    }
    nodes
}

/// Counts leaf nodes of the legal move tree; used to verify move generation.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut nodes = 0;
    for &m in &generate_pseudo_legal_moves(board) {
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
    #[test]
    fn static_exchange_evaluation() {
        use super::*;
        const V: [i32; 6] = [100, 300, 300, 500, 900, 10_000];
        let see_of = |fen: &str, text: &str| {
            let board = Board::from_fen(fen).unwrap();
            let m = legal_moves(&board)
                .into_iter()
                .find(|m| m.to_string() == text)
                .unwrap_or_else(|| panic!("{text} not legal in {fen}"));
            see(&board, m, &V)
        };
        // An undefended knight: +300.
        assert_eq!(see_of("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 300);
        // A knight defended by a pawn, taken by a pawn: +300 - 100 = +200.
        assert_eq!(see_of("4k3/8/2p5/3n4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 200);
        // Queen takes a pawn defended by a pawn: +100 - 900 = -800.
        assert_eq!(see_of("4k3/2p5/3p4/8/8/8/3Q4/4K3 w - - 0 1", "d2d6"), -800);
        // Rook takes a rook defended by a rook, with a second rook behind
        // ours (an x-ray), kings out of reach: +500, -500, +500.
        assert_eq!(see_of("3r3k/3r4/8/8/8/8/3R4/3RK3 w - - 0 1", "d2d7"), 500);
        // The same without our second rook: we lose the exchange back, 0.
        assert_eq!(see_of("3rk3/3r4/8/8/8/8/3R4/4K3 w - - 0 1", "d2d7"), 0);
        // A quiet move to a square the opponent's pawn attacks: -300.
        assert_eq!(see_of("4k3/8/4p3/8/8/2N5/8/4K3 w - - 0 1", "c3d5"), -300);
        // En passant, undefended: +100.
        assert_eq!(see_of("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), 100);
    }

    use super::*;
    use crate::board::START_FEN;

    // Reference counts from https://www.chessprogramming.org/Perft_Results
    fn check(fen: &str, expected: &[u64]) {
        let board = Board::from_fen(fen).unwrap();
        for (i, &count) in expected.iter().enumerate() {
            let depth = i as u32 + 1;
            assert_eq!(perft(&board, depth), count, "{fen} depth {depth}");
            let mut in_place = board.clone();
            assert_eq!(
                perft_unmake(&mut in_place, depth),
                count,
                "{fen} depth {depth} (make/unmake)"
            );
            assert_eq!(in_place, board, "make/unmake changed the board");
        }
    }

    /// Walks the move tree: after every make and unmake, the board must be
    /// identical to before, and `make` must give the same board as copying.
    fn assert_unmake_restores(board: &mut Board, depth: u32) {
        if depth == 0 {
            return;
        }
        for &m in &generate_pseudo_legal_moves(board) {
            let before = board.clone();
            let mut copied = board.clone();
            copied.make_move(m);
            let undo = board.make(m);
            assert_eq!(*board, copied, "make {m} in {}", before.to_fen());
            if !in_check(board, before.side) {
                assert_unmake_restores(board, depth - 1);
            }
            board.unmake(m, undo);
            assert_eq!(*board, before, "unmake {m} in {}", before.to_fen());
        }
    }

    #[test]
    fn unmake_restores_every_field() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            // En passant both ways, and promotions with and without capture.
            "4k3/1P6/8/3pP3/8/8/5p2/4K1N1 w - d6 0 40",
        ] {
            assert_unmake_restores(&mut Board::from_fen(fen).unwrap(), 3);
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

    /// Walks the move tree checking that the bitboards and the grid agree.
    fn assert_bitboards_match_grid(board: &Board, depth: u32) {
        let mut pieces = [[0; 6]; 2];
        for (square, piece) in board.grid.iter().enumerate() {
            if let Some(p) = piece {
                pieces[p.color.index()][p.kind.index()] |= 1u64 << square;
            }
        }
        assert_eq!(board.pieces, pieces, "{}", board.to_fen());
        for color in 0..2 {
            let all = pieces[color].iter().fold(0, |a, b| a | b);
            assert_eq!(board.colors[color], all, "{}", board.to_fen());
        }
        if depth == 0 {
            return;
        }
        for m in legal_moves(board) {
            assert_bitboards_match_grid(&try_move(board, m).unwrap(), depth - 1);
        }
    }

    #[test]
    fn bitboards_match_grid() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ] {
            assert_bitboards_match_grid(&Board::from_fen(fen).unwrap(), 3);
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
