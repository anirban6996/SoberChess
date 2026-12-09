//! Playing strength: making the engine weaker on purpose.
//!
//! A level runs from 1 (weakest) to 20 (full strength). Below 20 the engine is
//! handicapped in two ways:
//!
//! 1. **It searches less.** A node cap stops each search early, so it sees fewer
//!    moves ahead. The cap grows about 1.65x per level.
//! 2. **It misjudges positions.** Random noise is added to every evaluation, so
//!    it sometimes prefers a worse position. The noise shrinks as the level goes
//!    up. A level-1 engine can be off by more than two pawns.
//!
//! Noise alone makes moves look random; a node cap alone makes the engine
//! tactically short-sighted but never "careless". Together they blunder more
//! like a person.
//!
//! The noise for a position comes from its Zobrist hash mixed with a seed. So a
//! position gets the same noise every time the search meets it within a game
//! (the transposition table stays consistent), and a different seed each game
//! means the engine doesn't play the same mistakes every time.
//!
//! `ELO_BY_LEVEL` maps levels to ratings, so a GUI can ask for an Elo instead of
//! a level (UCI_LimitStrength + UCI_Elo). See docs/ELO.md for how it's measured.

pub const MIN_LEVEL: u32 = 1;
pub const MAX_LEVEL: u32 = 20;

/// Rating at a few levels, on the same scale as docs/ELO.md (Stockfish's
/// UCI_Elo, roughly CCRL 40/4). Levels in between are interpolated.
///
/// These are ESTIMATES, not measurements yet: only level 20 (full strength)
/// has been measured. Run scripts/calibrate_strength.sh and paste in the
/// table it prints.
const ELO_BY_LEVEL: [(f64, f64); 6] = [
    (1.0, 1000.0),
    (5.0, 1300.0),
    (10.0, 1600.0),
    (15.0, 1850.0),
    (19.0, 2050.0),
    (20.0, 2160.0),
];

pub const MIN_ELO: u32 = 1000;
pub const MAX_ELO: u32 = 2160;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Strength {
    /// 1.0..=20.0. Fractional levels come from UCI_Elo.
    level: f64,
}

impl Strength {
    pub const FULL: Strength = Strength {
        level: MAX_LEVEL as f64,
    };

    pub fn from_level(level: u32) -> Strength {
        Strength {
            level: level.clamp(MIN_LEVEL, MAX_LEVEL) as f64,
        }
    }

    /// The level whose measured rating is `elo`, interpolating between the
    /// measured points.
    pub fn from_elo(elo: u32) -> Strength {
        let elo = (elo.clamp(MIN_ELO, MAX_ELO)) as f64;
        let level = ELO_BY_LEVEL
            .windows(2)
            .find(|w| elo <= w[1].1)
            .map(|w| {
                let ((l0, e0), (l1, e1)) = (w[0], w[1]);
                l0 + (elo - e0) / (e1 - e0) * (l1 - l0)
            })
            .unwrap_or(MAX_LEVEL as f64);
        Strength { level }
    }

    pub fn is_full(self) -> bool {
        self.level >= MAX_LEVEL as f64
    }

    /// Most nodes one search may visit, or `None` at full strength.
    pub fn node_limit(self) -> Option<u64> {
        (!self.is_full()).then(|| (40.0 * 1.65f64.powf(self.level - 1.0)) as u64)
    }

    /// Largest noise added to an evaluation, in centipawns (1/100 of a pawn).
    pub fn noise_centipawns(self) -> i32 {
        if self.is_full() {
            0
        } else {
            ((MAX_LEVEL as f64 - self.level) * 12.0).round() as i32
        }
    }

    /// The noise for one position: a number in `-max..=max` that depends only
    /// on the position's hash and the seed.
    pub fn noise(self, hash: u64, seed: u64) -> i32 {
        let max = self.noise_centipawns();
        if max == 0 {
            return 0;
        }
        let spread = (2 * max + 1) as u64;
        (mix(hash ^ seed) % spread) as i32 - max
    }
}

/// SplitMix64's finaliser: scrambles the bits of `x` so that nearby inputs give
/// unrelated outputs. Zobrist hashes are already random, but XORing in a seed
/// would only flip the same bits in every hash without this.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_strength_has_no_handicap() {
        assert_eq!(Strength::FULL.node_limit(), None);
        assert_eq!(Strength::FULL.noise(12345, 678), 0);
        assert_eq!(Strength::from_level(20), Strength::FULL);
    }

    #[test]
    fn weaker_levels_search_less_and_guess_more() {
        let (weak, strong) = (Strength::from_level(1), Strength::from_level(19));
        assert!(weak.node_limit().unwrap() < strong.node_limit().unwrap());
        assert!(weak.noise_centipawns() > strong.noise_centipawns());
    }

    #[test]
    fn noise_stays_in_range_and_repeats() {
        let s = Strength::from_level(5);
        let max = s.noise_centipawns();
        for hash in 0..1000u64 {
            let n = s.noise(hash.wrapping_mul(0x9e37_79b9_7f4a_7c15), 42);
            assert!((-max..=max).contains(&n));
        }
        assert_eq!(s.noise(99, 7), s.noise(99, 7));
    }

    #[test]
    fn elo_maps_onto_levels() {
        assert_eq!(Strength::from_elo(MIN_ELO), Strength::from_level(1));
        assert_eq!(Strength::from_elo(MAX_ELO), Strength::FULL);
        assert_eq!(Strength::from_elo(1600), Strength::from_level(10));
        let between = Strength::from_elo(1450);
        assert!(between.level > 5.0 && between.level < 10.0);
    }
}
