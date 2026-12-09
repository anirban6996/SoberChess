//! Bitboards: a set of squares stored as one 64-bit integer, one bit per square.
//!
//! Bit `n` stands for square `n`, using the same numbering as the rest of the
//! engine (0 = a8, 7 = h8, 56 = a1, 63 = h1). So "all white pawns" is a single
//! `u64`, and questions about many squares at once become a few CPU
//! instructions:
//!
//! | Question                          | Bitboard code                 |
//! |-----------------------------------|-------------------------------|
//! | Is square `s` in the set?         | `set & bit(s) != 0`           |
//! | Squares in both sets              | `a & b`                       |
//! | Squares in either set             | `a \| b`                      |
//! | Squares not in the set            | `!set`                        |
//! | How many squares?                 | `set.count_ones()`            |
//! | Lowest square in the set          | `set.trailing_zeros()`        |
//! | Visit every square                | `for s in squares(set)`       |
//!
//! All the tables below are computed by the compiler (`const`), so they cost
//! nothing at start-up and live in the binary's read-only data.

pub type Bitboard = u64;

/// The set containing only `square`.
pub const fn bit(square: usize) -> Bitboard {
    1 << square
}

/// Iterates over the squares in a set, lowest first.
pub fn squares(mut set: Bitboard) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if set == 0 {
            return None;
        }
        let square = set.trailing_zeros() as usize;
        set &= set - 1; // clear the lowest set bit
        Some(square)
    })
}

/// The lowest square in a non-empty set.
pub fn first_square(set: Bitboard) -> Option<usize> {
    (set != 0).then(|| set.trailing_zeros() as usize)
}

/// Row 0 is rank 8 (squares 0..8), row 7 is rank 1 (squares 56..64).
pub const fn row_mask(row: usize) -> Bitboard {
    0xFF << (row * 8)
}

/// Column 0 is the a-file.
pub const fn file_mask(file: usize) -> Bitboard {
    0x0101_0101_0101_0101 << file
}

/// Square reached from `square` by moving `df` files and `dr` rows, or `None`
/// if that leaves the board. Working in file/row coordinates means a step can
/// never wrap from the h-file round to the a-file.
const fn step(square: usize, df: i32, dr: i32) -> Option<usize> {
    let file = (square % 8) as i32 + df;
    let row = (square / 8) as i32 + dr;
    if file >= 0 && file < 8 && row >= 0 && row < 8 {
        Some((row * 8 + file) as usize)
    } else {
        None
    }
}

/// For each square, the set of squares one jump away by each `(df, dr)`.
const fn leaper_table(offsets: &[(i32, i32)]) -> [Bitboard; 64] {
    let mut table = [0; 64];
    let mut square = 0;
    while square < 64 {
        let mut i = 0;
        while i < offsets.len() {
            if let Some(to) = step(square, offsets[i].0, offsets[i].1) {
                table[square] |= bit(to);
            }
            i += 1;
        }
        square += 1;
    }
    table
}

pub const KNIGHT_ATTACKS: [Bitboard; 64] = leaper_table(&[
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
]);

pub const KING_ATTACKS: [Bitboard; 64] = leaper_table(&[
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
]);

/// `PAWN_ATTACKS[color][square]`: the squares a pawn of `color` on `square`
/// attacks. White pawns move toward row 0, so they attack one row up.
pub const PAWN_ATTACKS: [[Bitboard; 64]; 2] = [
    leaper_table(&[(-1, -1), (1, -1)]),
    leaper_table(&[(-1, 1), (1, 1)]),
];

/// The eight sliding directions, as `(df, dr)`. The first four are the rook's,
/// the last four the bishop's.
const DIRECTIONS: [(i32, i32); 8] = [
    (0, -1),  // north (toward rank 8): square index goes down
    (0, 1),   // south: up
    (1, 0),   // east: up
    (-1, 0),  // west: down
    (-1, -1), // north-west: down
    (1, 1),   // south-east: up
    (-1, 1),  // south-west: up
    (1, -1),  // north-east: down
];

/// Whether walking in direction `dir` makes the square index go up. That
/// decides whether the nearest blocker is the lowest or the highest set bit.
const fn increasing(dir: usize) -> bool {
    let (df, dr) = DIRECTIONS[dir];
    dr > 0 || (dr == 0 && df > 0)
}

/// `RAYS[dir][square]`: every square from `square` to the edge of the board in
/// direction `dir`, not including `square` itself.
const RAYS: [[Bitboard; 64]; 8] = {
    let mut rays = [[0; 64]; 8];
    let mut dir = 0;
    while dir < 8 {
        let mut square = 0;
        while square < 64 {
            let mut current = square;
            while let Some(next) = step(current, DIRECTIONS[dir].0, DIRECTIONS[dir].1) {
                rays[dir][square] |= bit(next);
                current = next;
            }
            square += 1;
        }
        dir += 1;
    }
    rays
};

/// The squares a slider on `square` reaches in direction `dir`, given the
/// occupied squares: the ray up to and including the first piece in the way.
///
/// The trick: find the nearest blocker, then remove everything behind it,
/// which is exactly the same ray started from the blocker's square.
fn ray_attacks(dir: usize, square: usize, occupied: Bitboard) -> Bitboard {
    let ray = RAYS[dir][square];
    let blockers = ray & occupied;
    if blockers == 0 {
        return ray;
    }
    let nearest = if increasing(dir) {
        blockers.trailing_zeros() as usize
    } else {
        63 - blockers.leading_zeros() as usize
    };
    ray ^ RAYS[dir][nearest]
}

pub fn rook_attacks(square: usize, occupied: Bitboard) -> Bitboard {
    (0..4).fold(0, |set, dir| set | ray_attacks(dir, square, occupied))
}

pub fn bishop_attacks(square: usize, occupied: Bitboard) -> Bitboard {
    (4..8).fold(0, |set, dir| set | ray_attacks(dir, square, occupied))
}

pub fn queen_attacks(square: usize, occupied: Bitboard) -> Bitboard {
    rook_attacks(square, occupied) | bishop_attacks(square, occupied)
}

/// Draws a set as an 8x8 grid, rank 8 at the top. Handy in a debugger or a
/// failing test: `println!("{}", bitboard::show(set))`.
#[allow(dead_code)]
pub fn show(set: Bitboard) -> String {
    let mut text = String::new();
    for row in 0..8 {
        text.push_str(&format!("{}  ", 8 - row));
        for file in 0..8 {
            text.push(if set & bit(row * 8 + file) != 0 {
                'x'
            } else {
                '.'
            });
            text.push(' ');
        }
        text.push('\n');
    }
    text.push_str("\n   a b c d e f g h\n");
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::square_from_notation as sq;
    use crate::piece::Color;

    fn set(names: &[&str]) -> Bitboard {
        names.iter().fold(0, |s, n| s | bit(sq(n).unwrap()))
    }

    #[test]
    fn knight_in_the_corner_has_two_moves() {
        assert_eq!(KNIGHT_ATTACKS[sq("a1").unwrap()], set(&["b3", "c2"]));
        assert_eq!(KNIGHT_ATTACKS[sq("e4").unwrap()].count_ones(), 8);
    }

    #[test]
    fn pawn_attacks_point_forward() {
        let e4 = sq("e4").unwrap();
        assert_eq!(PAWN_ATTACKS[Color::White.index()][e4], set(&["d5", "f5"]));
        assert_eq!(PAWN_ATTACKS[Color::Black.index()][e4], set(&["d3", "f3"]));
        // No wrapping from the a-file to the h-file.
        assert_eq!(PAWN_ATTACKS[0][sq("a2").unwrap()], set(&["b3"]));
    }

    #[test]
    fn rook_stops_at_the_first_blocker() {
        let occupied = set(&["d6", "b4", "d1"]);
        let expected = set(&[
            "d5", "d6", // up to the blocker on d6, including it
            "d3", "d2", "d1", // down to d1
            "c4", "b4", // left to b4
            "e4", "f4", "g4", "h4", // right to the edge
        ]);
        assert_eq!(rook_attacks(sq("d4").unwrap(), occupied), expected);
    }

    #[test]
    fn bishop_on_empty_board() {
        assert_eq!(bishop_attacks(sq("a1").unwrap(), 0).count_ones(), 7);
        assert_eq!(bishop_attacks(sq("d4").unwrap(), 0).count_ones(), 13);
    }

    #[test]
    fn squares_visits_lowest_first() {
        let found: Vec<usize> = squares(set(&["h1", "a8", "e4"])).collect();
        assert_eq!(found, vec![0, 36, 63]);
    }
}
