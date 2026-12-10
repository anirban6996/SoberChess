use std::fmt;

use crate::bitboard::{bit, first_square, Bitboard};
use crate::moves::{Move, MoveFlag};
use crate::piece::{Color, Piece, PieceType};
use crate::zobrist::KEYS;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Squares are indexed 0..64 with 0 = a8 and 63 = h1 (row-major from Black's side).
pub fn square_from_notation(notation: &str) -> Option<usize> {
    let mut chars = notation.chars();
    let file = chars.next()?;
    let rank = chars.next()?;
    if chars.next().is_some() || !('a'..='h').contains(&file) || !('1'..='8').contains(&rank) {
        return None;
    }
    let col = file as usize - 'a' as usize;
    let row = 8 - (rank as usize - '0' as usize);
    Some(row * 8 + col)
}

pub fn square_name(square: usize) -> String {
    let file = (b'a' + (square % 8) as u8) as char;
    let rank = (b'8' - (square / 8) as u8) as char;
    format!("{file}{rank}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CastlingRights {
    pub white_kingside: bool,
    pub white_queenside: bool,
    pub black_kingside: bool,
    pub black_queenside: bool,
}

impl CastlingRights {
    pub const NONE: CastlingRights = CastlingRights {
        white_kingside: false,
        white_queenside: false,
        black_kingside: false,
        black_queenside: false,
    };

    /// Packs the four rights into 0..16, for Zobrist keys.
    fn bits(self) -> usize {
        self.white_kingside as usize
            | (self.white_queenside as usize) << 1
            | (self.black_kingside as usize) << 2
            | (self.black_queenside as usize) << 3
    }

    /// Any move from or to one of these squares means the king or rook
    /// involved has moved or been captured, so the matching right is lost.
    fn update_for_square(&mut self, square: usize) {
        match square {
            60 => {
                self.white_kingside = false;
                self.white_queenside = false;
            }
            63 => self.white_kingside = false,
            56 => self.white_queenside = false,
            4 => {
                self.black_kingside = false;
                self.black_queenside = false;
            }
            7 => self.black_kingside = false,
            0 => self.black_queenside = false,
            _ => {}
        }
    }
}

/// The position. Pieces are stored twice, in two shapes that answer different
/// questions fast:
///
/// - `grid` answers "what is on this square?" with one array lookup.
/// - `pieces` and `colors` answer "where are all the white knights?" or "which
///   squares are occupied?" with one integer (see `bitboard.rs`).
///
/// Only `put_piece` and `remove_piece` change them, so the two can't disagree.
/// The test `bitboards_match_grid` checks that after every move.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    pub grid: [Option<Piece>; 64],
    /// `pieces[color][kind]`: the squares holding that piece.
    pub pieces: [[Bitboard; 6]; 2],
    /// `colors[color]`: the squares holding any piece of that color.
    pub colors: [Bitboard; 2],
    pub side: Color,
    pub castling: CastlingRights,
    pub en_passant: Option<usize>,
    /// Plies since the last capture or pawn move (for the 50-move rule).
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    /// Zobrist hash, kept up to date by `make_move`.
    pub hash: u64,
}

/// What `make` saves so `unmake` can restore the board exactly: the parts of
/// the old position that the move itself doesn't tell you.
///
/// Whose turn it was, and the move number, are worked out instead: the side
/// just flips back, and the move number only went up after a Black move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Undo {
    /// The piece the move took. After the move, its square shows the mover,
    /// so nothing else remembers it. For en passant, the pawn taken.
    pub captured: Option<Piece>,
    /// Can't be worked out: a king that left e1 and came back has lost its
    /// rights, but the position looks the same as before.
    pub castling: CastlingRights,
    /// Can't be worked out: any move clears it, and only the move before set it.
    pub en_passant: Option<usize>,
    /// Can't be worked out: a capture or pawn move resets it to 0.
    pub halfmove_clock: u32,
    /// Cheaper to save (8 bytes) than to undo every XOR.
    pub hash: u64,
}

impl Board {
    pub fn starting_position() -> Board {
        Board::from_fen(START_FEN).expect("start FEN is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let mut fields = fen.split_whitespace();
        let placement = fields.next().ok_or("missing piece placement")?;
        let side = fields.next().unwrap_or("w");
        let castling = fields.next().unwrap_or("-");
        let en_passant = fields.next().unwrap_or("-");
        let halfmove = fields.next().unwrap_or("0");
        let fullmove = fields.next().unwrap_or("1");

        let mut grid: [Option<Piece>; 64] = [None; 64];
        let rows: Vec<&str> = placement.split('/').collect();
        if rows.len() != 8 {
            return Err(format!("expected 8 ranks, got {}", rows.len()));
        }
        for (row, text) in rows.iter().enumerate() {
            let mut col = 0;
            for c in text.chars() {
                if let Some(skip) = c.to_digit(10) {
                    col += skip as usize;
                } else {
                    let piece = Piece::from_symbol(c).ok_or(format!("bad piece '{c}'"))?;
                    if col >= 8 {
                        return Err(format!("rank {} too long", 8 - row));
                    }
                    grid[row * 8 + col] = Some(piece);
                    col += 1;
                }
            }
            if col != 8 {
                return Err(format!("rank {} has {col} squares", 8 - row));
            }
        }

        let side = match side {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("bad side to move '{other}'")),
        };

        let mut rights = CastlingRights::NONE;
        for c in castling.chars() {
            match c {
                'K' => rights.white_kingside = true,
                'Q' => rights.white_queenside = true,
                'k' => rights.black_kingside = true,
                'q' => rights.black_queenside = true,
                '-' => {}
                other => return Err(format!("bad castling flag '{other}'")),
            }
        }

        let en_passant = match en_passant {
            "-" => None,
            sq => Some(square_from_notation(sq).ok_or(format!("bad en passant square '{sq}'"))?),
        };

        let mut board = Board {
            grid: [None; 64],
            pieces: [[0; 6]; 2],
            colors: [0; 2],
            side,
            castling: rights,
            en_passant,
            halfmove_clock: halfmove.parse().map_err(|_| "bad halfmove clock")?,
            fullmove_number: fullmove.parse().map_err(|_| "bad fullmove number")?,
            hash: 0,
        };
        for (square, piece) in grid.iter().enumerate() {
            if let Some(p) = *piece {
                board.put_piece(p, square);
            }
        }
        // put_piece also XORed the pieces into the hash; start again from the
        // full recompute so all the other fields are in it too.
        board.hash = board.compute_hash();
        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut fen = String::new();
        for row in 0..8 {
            let mut empty = 0;
            for col in 0..8 {
                match self.grid[row * 8 + col] {
                    None => empty += 1,
                    Some(p) => {
                        if empty > 0 {
                            fen.push_str(&empty.to_string());
                            empty = 0;
                        }
                        fen.push(p.symbol());
                    }
                }
            }
            if empty > 0 {
                fen.push_str(&empty.to_string());
            }
            if row < 7 {
                fen.push('/');
            }
        }
        fen.push_str(if self.side == Color::White {
            " w "
        } else {
            " b "
        });
        let c = self.castling;
        let mut rights = String::new();
        for (has, ch) in [
            (c.white_kingside, 'K'),
            (c.white_queenside, 'Q'),
            (c.black_kingside, 'k'),
            (c.black_queenside, 'q'),
        ] {
            if has {
                rights.push(ch);
            }
        }
        fen.push_str(if rights.is_empty() { "-" } else { &rights });
        fen.push(' ');
        fen.push_str(&self.en_passant.map_or("-".to_string(), square_name));
        fen.push_str(&format!(
            " {} {}",
            self.halfmove_clock, self.fullmove_number
        ));
        fen
    }

    /// Hash computed from scratch. `make_move` updates `hash` incrementally;
    /// this is the reference it must agree with.
    /// Panics if the board's parts disagree: the hash with a full recompute,
    /// the bitboards with the grid, or a side without exactly one king. The
    /// search calls it at every node in debug builds (`cargo test` without
    /// `--release`), so a make/unmake mistake is caught where it happens.
    #[cfg(debug_assertions)]
    pub fn assert_consistent(&self) {
        let mut pieces = [[0; 6]; 2];
        for (square, piece) in self.grid.iter().enumerate() {
            if let Some(p) = piece {
                pieces[p.color.index()][p.kind.index()] |= 1u64 << square;
            }
        }
        assert_eq!(self.pieces, pieces, "bitboards vs grid: {}", self.to_fen());
        for color in 0..2 {
            let all = pieces[color].iter().fold(0, |a, b| a | b);
            assert_eq!(self.colors[color], all, "colors vs grid: {}", self.to_fen());
            let kings = pieces[color][PieceType::King.index()].count_ones();
            assert_eq!(kings, 1, "king count: {}", self.to_fen());
        }
        assert_eq!(self.hash, self.compute_hash(), "hash: {}", self.to_fen());
    }

    pub fn compute_hash(&self) -> u64 {
        let mut hash = 0;
        for (square, piece) in self.grid.iter().enumerate() {
            if let Some(p) = piece {
                hash ^= KEYS.pieces[p.index()][square];
            }
        }
        hash ^= KEYS.castling[self.castling.bits()];
        if let Some(ep) = self.en_passant {
            hash ^= KEYS.en_passant_file[ep % 8];
        }
        if self.side == Color::Black {
            hash ^= KEYS.black_to_move;
        }
        hash
    }

    /// Applies a move for the side to move, without checking legality.
    pub fn make_move(&mut self, m: Move) {
        let actor = self.grid[m.from()].expect("make_move: no piece on from-square");
        let captured = self.grid[m.to()];

        // XOR out the state that is about to change.
        self.hash ^= KEYS.castling[self.castling.bits()];
        if let Some(ep) = self.en_passant {
            self.hash ^= KEYS.en_passant_file[ep % 8];
        }
        if captured.is_some() {
            self.remove_piece(m.to());
        }

        match m.flag {
            MoveFlag::EnPassant => {
                let victim_square = match actor.color {
                    Color::White => m.to() + 8,
                    Color::Black => m.to() - 8,
                };
                self.remove_piece(victim_square).expect("en passant victim");
            }
            MoveFlag::KingsideCastle => self.move_castling_rook(m.from() + 3, m.from() + 1),
            MoveFlag::QueensideCastle => self.move_castling_rook(m.from() - 4, m.from() - 1),
            _ => {}
        }

        let placed = match m.flag {
            MoveFlag::Promotion(kind) => Piece::new(kind, actor.color),
            _ => actor,
        };
        self.remove_piece(m.from());
        self.put_piece(placed, m.to());

        self.castling.update_for_square(m.from());
        self.castling.update_for_square(m.to());
        self.hash ^= KEYS.castling[self.castling.bits()];

        self.en_passant = match m.flag {
            MoveFlag::DoublePawnPush => Some((m.from() + m.to()) / 2),
            _ => None,
        };
        if let Some(ep) = self.en_passant {
            self.hash ^= KEYS.en_passant_file[ep % 8];
        }

        let resets_clock =
            actor.kind == PieceType::Pawn || captured.is_some() || m.flag == MoveFlag::EnPassant;
        self.halfmove_clock = if resets_clock {
            0
        } else {
            self.halfmove_clock + 1
        };
        if self.side == Color::Black {
            self.fullmove_number += 1;
        }
        self.side = self.side.opposite();
        self.hash ^= KEYS.black_to_move;
    }

    /// Passes the turn without moving: for null-move pruning in the search.
    /// Not a legal chess move, so never used outside the search tree.
    pub fn make_null_move(&mut self) {
        if let Some(ep) = self.en_passant.take() {
            self.hash ^= KEYS.en_passant_file[ep % 8];
        }
        // Resetting the clock stops the repetition check from looking back
        // past the null move: a position before it can't be repeated by a
        // line that skipped a turn.
        self.halfmove_clock = 0;
        self.side = self.side.opposite();
        self.hash ^= KEYS.black_to_move;
    }

    /// `make_null_move`, saving what `unmake_null` needs to take it back.
    pub fn make_null(&mut self) -> Undo {
        let undo = Undo {
            captured: None,
            castling: self.castling,
            en_passant: self.en_passant,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        };
        self.make_null_move();
        undo
    }

    /// Takes back the last `make_null`.
    pub fn unmake_null(&mut self, undo: Undo) {
        self.side = self.side.opposite();
        self.en_passant = undo.en_passant;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
    }

    /// Plays `m` on this board and returns what `unmake` needs to take it back.
    /// The move must be pseudo-legal; it may leave the mover in check (the
    /// caller tests that, then unmakes).
    pub fn make(&mut self, m: Move) -> Undo {
        let captured = match m.flag {
            MoveFlag::EnPassant => Some(Piece::new(PieceType::Pawn, self.side.opposite())),
            _ => self.grid[m.to()],
        };
        let undo = Undo {
            captured,
            castling: self.castling,
            en_passant: self.en_passant,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        };
        self.make_move(m);
        undo
    }

    /// Takes back `m`, which must be the last move made with `make`, and
    /// leaves the board exactly as it was before (the tests compare every field).
    pub fn unmake(&mut self, m: Move, undo: Undo) {
        // The side that made the move.
        self.side = self.side.opposite();
        if self.side == Color::Black {
            self.fullmove_number -= 1;
        }

        // The mover goes back; a promoted piece turns back into a pawn.
        let placed = self
            .remove_piece(m.to())
            .expect("unmake: no piece on to-square");
        let actor = match m.flag {
            MoveFlag::Promotion(_) => Piece::new(PieceType::Pawn, self.side),
            _ => placed,
        };
        self.put_piece(actor, m.from());

        match m.flag {
            MoveFlag::EnPassant => {
                // The taken pawn was beside the mover's start, not on `m.to()`.
                let victim_square = match self.side {
                    Color::White => m.to() + 8,
                    Color::Black => m.to() - 8,
                };
                self.put_piece(undo.captured.expect("en passant victim"), victim_square);
            }
            MoveFlag::KingsideCastle => self.move_castling_rook(m.from() + 1, m.from() + 3),
            MoveFlag::QueensideCastle => self.move_castling_rook(m.from() - 1, m.from() - 4),
            _ => {
                if let Some(piece) = undo.captured {
                    self.put_piece(piece, m.to());
                }
            }
        }

        self.castling = undo.castling;
        self.en_passant = undo.en_passant;
        self.halfmove_clock = undo.halfmove_clock;
        // put_piece and remove_piece XORed the hash on the way; the saved
        // value replaces all of that.
        self.hash = undo.hash;
    }

    fn move_castling_rook(&mut self, from: usize, to: usize) {
        let rook = self.remove_piece(from).expect("castling rook");
        self.put_piece(rook, to);
    }

    /// Puts `piece` on an empty `square`, updating the grid, the bitboards
    /// and the hash together.
    fn put_piece(&mut self, piece: Piece, square: usize) {
        debug_assert!(self.grid[square].is_none(), "put_piece: square taken");
        self.grid[square] = Some(piece);
        self.pieces[piece.color.index()][piece.kind.index()] |= bit(square);
        self.colors[piece.color.index()] |= bit(square);
        self.hash ^= KEYS.pieces[piece.index()][square];
    }

    /// Empties `square`, returning what was there.
    fn remove_piece(&mut self, square: usize) -> Option<Piece> {
        let piece = self.grid[square].take()?;
        // XOR flips the bit: it was 1 (the piece was there), now it's 0.
        self.pieces[piece.color.index()][piece.kind.index()] ^= bit(square);
        self.colors[piece.color.index()] ^= bit(square);
        self.hash ^= KEYS.pieces[piece.index()][square];
        Some(piece)
    }

    /// The squares holding `kind` pieces of `color`.
    pub fn pieces_of(&self, kind: PieceType, color: Color) -> Bitboard {
        self.pieces[color.index()][kind.index()]
    }

    /// Every occupied square.
    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    pub fn king_square(&self, color: Color) -> Option<usize> {
        first_square(self.pieces_of(PieceType::King, color))
    }

    /// True when neither side can possibly checkmate: bare kings, or a king and a
    /// single minor piece against a bare king.
    pub fn is_insufficient_material(&self) -> bool {
        let count = |kind| {
            (self.pieces_of(kind, Color::White) | self.pieces_of(kind, Color::Black)).count_ones()
        };
        count(PieceType::Pawn) + count(PieceType::Rook) + count(PieceType::Queen) == 0
            && count(PieceType::Knight) + count(PieceType::Bishop) <= 1
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f)?;
        for row in 0..8 {
            write!(f, "{}  ", 8 - row)?;
            for col in 0..8 {
                let c = self.grid[row * 8 + col].map_or('.', Piece::symbol);
                write!(f, "{c} ")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "\n   a b c d e f g h")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn null_move_keeps_the_hash_consistent() {
        let fen = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2";
        let mut board = super::Board::from_fen(fen).unwrap();
        let side = board.side;
        board.make_null_move();
        assert_eq!(board.side, side.opposite());
        assert_eq!(board.en_passant, None);
        assert_eq!(board.hash, board.compute_hash());
    }

    use super::*;

    #[test]
    fn notation_round_trips() {
        assert_eq!(square_from_notation("a8"), Some(0));
        assert_eq!(square_from_notation("h1"), Some(63));
        assert_eq!(square_from_notation("e2"), Some(52));
        assert_eq!(square_from_notation("i1"), None);
        for sq in 0..64 {
            assert_eq!(square_from_notation(&square_name(sq)), Some(sq));
        }
    }

    #[test]
    fn fen_round_trips() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 12 40",
        ] {
            assert_eq!(Board::from_fen(fen).unwrap().to_fen(), fen);
        }
    }

    #[test]
    fn insufficient_material() {
        let draw = |fen| Board::from_fen(fen).unwrap().is_insufficient_material();
        assert!(draw("8/8/4k3/8/8/3K4/8/8 w - - 0 1"));
        assert!(draw("8/8/4k3/8/8/3KN3/8/8 w - - 0 1"));
        assert!(!draw("8/8/4k3/8/8/3KR3/8/8 w - - 0 1"));
        assert!(!draw("8/8/4k3/8/8/3KP3/8/8 w - - 0 1"));
    }
}
