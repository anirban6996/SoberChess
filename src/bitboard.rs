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

/// Rook attacks by walking the four rays. Builds the magic tables, and checks them.
fn rook_attacks_slow(square: usize, occupied: Bitboard) -> Bitboard {
    (0..4).fold(0, |set, dir| set | ray_attacks(dir, square, occupied))
}

/// Bishop attacks by walking the four diagonal rays.
fn bishop_attacks_slow(square: usize, occupied: Bitboard) -> Bitboard {
    (4..8).fold(0, |set, dir| set | ray_attacks(dir, square, occupied))
}

// ---------------------------------------------------------------------------
// Magic bitboards
// ---------------------------------------------------------------------------
//
// A slider's attacks depend only on the pieces on its lines, not counting the
// last square of each line (a piece there blocks nothing beyond it). Those
// squares are the square's `mask`: at most 12 for a rook, 9 for a bishop.
// Every pattern of pieces on the mask is a subset of it, at most 2^12 = 4096.
//
// Multiply the pattern by a well-chosen 64-bit number (the magic) and keep the
// top `bits` bits: for a good magic, patterns with different attacks always
// land on different indices. Then attacks are one table read:
//
//     TABLE[offset + ((occupied & mask) * magic) >> (64 - bits)]
//
// The magics aren't copied from anywhere: `find_magic` tries random sparse
// numbers until one works for that square, at start-up (about 0.25 s in all,
// measured on the laptop; before any UCI command, so not on the game clock).

/// Seed for the magic search. Any value works; it only decides which of the
/// many working magics are found.
/// origin: guess.
const MAGIC_SEED: u64 = 0x50BE_2C4E_5500_0001;

struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    offset: usize,
}

struct Magics {
    rook: [Magic; 64],
    bishop: [Magic; 64],
    table: Vec<Bitboard>,
}

static MAGICS: std::sync::LazyLock<Magics> = std::sync::LazyLock::new(build_magics);

impl Magic {
    fn index(&self, occupied: Bitboard) -> usize {
        self.offset + ((occupied & self.mask).wrapping_mul(self.magic) >> self.shift) as usize
    }
}

/// The squares whose occupancy matters for a slider on `square` moving in
/// `dirs`: each ray without its last square.
fn relevant_mask(square: usize, dirs: std::ops::Range<usize>) -> Bitboard {
    let mut mask = 0;
    for dir in dirs {
        let ray = RAYS[dir][square];
        if ray == 0 {
            continue;
        }
        let last = if increasing(dir) {
            63 - ray.leading_zeros() as usize
        } else {
            ray.trailing_zeros() as usize
        };
        mask |= ray & !bit(last);
    }
    mask
}

/// Finds a magic for one square and fills its part of `table`. Returns it.
fn find_magic(
    square: usize,
    mask: Bitboard,
    slow: fn(usize, Bitboard) -> Bitboard,
    table: &mut Vec<Bitboard>,
    rng: &mut u64,
) -> Magic {
    let bits = mask.count_ones();
    let size = 1usize << bits;
    // Every subset of the mask with its attacks ("carry-rippler" enumeration).
    let mut patterns = Vec::with_capacity(size);
    let mut subset: Bitboard = 0;
    loop {
        patterns.push((subset, slow(square, subset)));
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }
    let offset = table.len();
    table.resize(offset + size, 0);
    let mut used = vec![0u32; size]; // which attempt last wrote each slot
    let mut next = || {
        let (state, value) = crate::zobrist::split_mix(*rng);
        *rng = state;
        value
    };
    for attempt in 1u32.. {
        // Sparse numbers (few bits set) work far more often.
        let magic = next() & next() & next();
        // Quick reject: the top byte of mask * magic should have several bits.
        if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        let candidate = Magic {
            mask,
            magic,
            shift: 64 - bits,
            offset,
        };
        let fits = patterns.iter().all(|&(pattern, attacks)| {
            let slot = candidate.index(pattern) - offset;
            if used[slot] != attempt {
                used[slot] = attempt;
                table[offset + slot] = attacks;
                true
            } else {
                table[offset + slot] == attacks
            }
        });
        if fits {
            return candidate;
        }
    }
    unreachable!()
}

fn build_magics() -> Magics {
    let mut table = Vec::new();
    let mut rng = MAGIC_SEED;
    let rook = std::array::from_fn(|sq| {
        find_magic(
            sq,
            relevant_mask(sq, 0..4),
            rook_attacks_slow,
            &mut table,
            &mut rng,
        )
    });
    let bishop = std::array::from_fn(|sq| {
        find_magic(
            sq,
            relevant_mask(sq, 4..8),
            bishop_attacks_slow,
            &mut table,
            &mut rng,
        )
    });
    Magics {
        rook,
        bishop,
        table,
    }
}

/// Builds the magic tables now instead of on first use, so the first search
/// isn't the one that pays for it. (The lab builds them on first use.)
#[allow(dead_code)]
pub fn init() {
    std::sync::LazyLock::force(&MAGICS);
}

pub fn rook_attacks(square: usize, occupied: Bitboard) -> Bitboard {
    let m = &*MAGICS;
    m.table[m.rook[square].index(occupied)]
}

pub fn bishop_attacks(square: usize, occupied: Bitboard) -> Bitboard {
    let m = &*MAGICS;
    m.table[m.bishop[square].index(occupied)]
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

    #[test]
    fn magic_attacks_match_the_ray_walk() {
        let mut rng = 7u64;
        for square in 0..64 {
            for _ in 0..2000 {
                let (state, a) = crate::zobrist::split_mix(rng);
                let (state, b) = crate::zobrist::split_mix(state);
                rng = state;
                let occupied = a & b; // about a quarter of the squares
                assert_eq!(
                    rook_attacks(square, occupied),
                    rook_attacks_slow(square, occupied)
                );
                assert_eq!(
                    bishop_attacks(square, occupied),
                    bishop_attacks_slow(square, occupied)
                );
            }
            // Every pattern on the mask, too.
            for (dirs, fast, slow) in [
                (
                    0..4,
                    rook_attacks as fn(usize, Bitboard) -> Bitboard,
                    rook_attacks_slow as fn(usize, Bitboard) -> Bitboard,
                ),
                (4..8, bishop_attacks, bishop_attacks_slow),
            ] {
                let mask = relevant_mask(square, dirs);
                let mut subset: Bitboard = 0;
                loop {
                    assert_eq!(fast(square, subset), slow(square, subset));
                    subset = subset.wrapping_sub(mask) & mask;
                    if subset == 0 {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn magic_table_sizes() {
        // Rook masks have 10-12 squares, bishop masks 5-9.
        let m = &*MAGICS;
        assert!(m
            .rook
            .iter()
            .all(|r| (10..=12).contains(&r.mask.count_ones())));
        assert!(m
            .bishop
            .iter()
            .all(|b| (5..=9).contains(&b.mask.count_ones())));
        assert_eq!(m.table.len(), 102_400 + 5_248);
    }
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
