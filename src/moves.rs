use std::fmt;

use crate::board::square_name;
use crate::piece::PieceType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveFlag {
    /// A normal move to an empty square.
    Quiet,
    /// Taking an enemy piece.
    Capture,
    /// A pawn moving two squares from its starting rank.
    DoublePawnPush,
    /// The sneaky pawn capture.
    EnPassant,
    /// O-O
    KingsideCastle,
    /// O-O-O
    QueensideCastle,
    /// Pawn reaches the last rank and becomes the given piece.
    Promotion(PieceType),
}

/// A move in 3 bytes: two squares (0–63 fit in a byte) and the flag (one byte:
/// the compiler packs `Promotion(PieceType)` into the same byte as the other
/// kinds). Small moves make move lists, killers and the PV cheap to copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    from: u8,
    to: u8,
    pub flag: MoveFlag,
}

impl Move {
    pub const fn new(from: usize, to: usize, flag: MoveFlag) -> Move {
        debug_assert!(from < 64 && to < 64);
        Move {
            from: from as u8,
            to: to as u8,
            flag,
        }
    }

    pub const fn from(self) -> usize {
        self.from as usize
    }

    pub const fn to(self) -> usize {
        self.to as usize
    }
}

/// Long algebraic (UCI-style) notation, e.g. `e2e4`, `e7e8q`.
impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", square_name(self.from()), square_name(self.to()))?;
        if let MoveFlag::Promotion(kind) = self.flag {
            let c = match kind {
                PieceType::Queen => 'q',
                PieceType::Rook => 'r',
                PieceType::Bishop => 'b',
                PieceType::Knight => 'n',
                _ => '?',
            };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_move_is_three_bytes() {
        assert_eq!(std::mem::size_of::<MoveFlag>(), 1);
        assert_eq!(std::mem::size_of::<Move>(), 3);
        assert_eq!(std::mem::size_of::<Option<Move>>(), 3);
    }
}
