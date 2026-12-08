use std::fmt;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    pub grid: [Option<Piece>; 64],
    pub side: Color,
    pub castling: CastlingRights,
    pub en_passant: Option<usize>,
    /// Plies since the last capture or pawn move (for the 50-move rule).
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    /// Zobrist hash, kept up to date by `make_move`.
    pub hash: u64,
    /// Cached king squares, indexed by `Color::index()`.
    king_squares: [Option<usize>; 2],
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

        let mut grid = [None; 64];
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
            grid,
            side,
            castling: rights,
            en_passant,
            halfmove_clock: halfmove.parse().map_err(|_| "bad halfmove clock")?,
            fullmove_number: fullmove.parse().map_err(|_| "bad fullmove number")?,
            hash: 0,
            king_squares: [None; 2],
        };
        for color in [Color::White, Color::Black] {
            board.king_squares[color.index()] = board
                .grid
                .iter()
                .position(|&p| p == Some(Piece::new(PieceType::King, color)));
        }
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
        let actor = self.grid[m.from].expect("make_move: no piece on from-square");
        let captured = self.grid[m.to];
        let piece_key = |p: Piece, square: usize| KEYS.pieces[p.index()][square];

        // XOR out the state that is about to change.
        self.hash ^= KEYS.castling[self.castling.bits()];
        if let Some(ep) = self.en_passant {
            self.hash ^= KEYS.en_passant_file[ep % 8];
        }
        if let Some(victim) = captured {
            self.hash ^= piece_key(victim, m.to);
        }

        match m.flag {
            MoveFlag::EnPassant => {
                let victim_square = match actor.color {
                    Color::White => m.to + 8,
                    Color::Black => m.to - 8,
                };
                let victim = self.grid[victim_square].take().expect("en passant victim");
                self.hash ^= piece_key(victim, victim_square);
            }
            MoveFlag::KingsideCastle => self.move_castling_rook(m.from + 3, m.from + 1),
            MoveFlag::QueensideCastle => self.move_castling_rook(m.from - 4, m.from - 1),
            _ => {}
        }

        let placed = match m.flag {
            MoveFlag::Promotion(kind) => Piece::new(kind, actor.color),
            _ => actor,
        };
        self.grid[m.from] = None;
        self.grid[m.to] = Some(placed);
        self.hash ^= piece_key(actor, m.from) ^ piece_key(placed, m.to);

        if actor.kind == PieceType::King {
            self.king_squares[actor.color.index()] = Some(m.to);
        }

        self.castling.update_for_square(m.from);
        self.castling.update_for_square(m.to);
        self.hash ^= KEYS.castling[self.castling.bits()];

        self.en_passant = match m.flag {
            MoveFlag::DoublePawnPush => Some((m.from + m.to) / 2),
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

    fn move_castling_rook(&mut self, from: usize, to: usize) {
        let rook = self.grid[from].take().expect("castling rook");
        self.grid[to] = Some(rook);
        self.hash ^= KEYS.pieces[rook.index()][from] ^ KEYS.pieces[rook.index()][to];
    }

    pub fn king_square(&self, color: Color) -> Option<usize> {
        self.king_squares[color.index()]
    }

    /// True when neither side can possibly checkmate: bare kings, or a king and a
    /// single minor piece against a bare king.
    pub fn is_insufficient_material(&self) -> bool {
        let mut minors = 0;
        for piece in self.grid.iter().flatten() {
            match piece.kind {
                PieceType::King => {}
                PieceType::Knight | PieceType::Bishop => minors += 1,
                PieceType::Pawn | PieceType::Rook | PieceType::Queen => return false,
            }
        }
        minors <= 1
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
