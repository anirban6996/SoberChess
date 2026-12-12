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

/// The most pseudo-legal moves any position can have: 9 queens × 27 + 2 rooks
/// × 14 + 2 bishops × 13 + 2 knights × 8 + a king's 8 + 2 castlings. (A pawn
/// about to promote has at most 12 moves, fewer than the queen it could become.)
/// origin: derived.
pub const MAX_MOVES: usize = 9 * 27 + 2 * 14 + 2 * 13 + 2 * 8 + 8 + 2;

/// A list of moves on the stack instead of the heap: the search makes one at
/// every node, millions a second, and a `Vec` would allocate and free each
/// time. Reads like a slice (`len`, indexing, `iter`, `swap`).
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    pub const fn new() -> MoveList {
        MoveList {
            moves: [Move::new(0, 0, MoveFlag::Quiet); MAX_MOVES],
            len: 0,
        }
    }

    pub fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }

    /// Keeps only the moves for which `keep` is true, in order.
    pub fn retain(&mut self, mut keep: impl FnMut(Move) -> bool) {
        let mut kept = 0;
        for i in 0..self.len {
            if keep(self.moves[i]) {
                self.moves[kept] = self.moves[i];
                kept += 1;
            }
        }
        self.len = kept;
    }
}

impl Default for MoveList {
    fn default() -> MoveList {
        MoveList::new()
    }
}

impl std::ops::Deref for MoveList {
    type Target = [Move];
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

impl std::ops::DerefMut for MoveList {
    fn deref_mut(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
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
    fn move_list_push_retain_and_slice() {
        let mut list = MoveList::new();
        for to in 0..10 {
            list.push(Move::new(0, to, MoveFlag::Quiet));
        }
        assert_eq!(list.len(), 10);
        list.retain(|m| m.to() % 2 == 0);
        let tos: Vec<usize> = list.iter().map(|m| m.to()).collect();
        assert_eq!(tos, [0, 2, 4, 6, 8]);
        list.swap(0, 4);
        assert_eq!(list[0].to(), 8);
        assert_eq!(MAX_MOVES, 323);
    }

    #[test]
    fn a_move_is_three_bytes() {
        assert_eq!(std::mem::size_of::<MoveFlag>(), 1);
        assert_eq!(std::mem::size_of::<Move>(), 3);
        assert_eq!(std::mem::size_of::<Option<Move>>(), 3);
    }
}
