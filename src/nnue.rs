//! NNUE: a small neural network as the evaluation, built and trained from
//! scratch on SoberChess's own games (trainer/train.py).
//!
//! The network, for a position with side to move `us`:
//!
//! ```text
//!   768 inputs per point of view     one per (piece is ours/theirs, kind, square)
//!     → H hidden values, twice       once from our point of view, once from theirs
//!     → clipped ReLU                 clamp to [0, 1]
//!     → 1 output                     centipawns, for the side to move
//! ```
//!
//! "Efficiently updatable" (the UE in NNUE): the first layer is a sum of one
//! weight column per piece on the board. A move changes two or three pieces,
//! so instead of summing ~32 columns again, the search keeps that sum (the
//! *accumulator*) and adds or subtracts only the columns that changed.
//!
//! Integers, not floats: the first layer is `i16` scaled by `QA`, and the output
//! weights `i16` scaled by `QB`. Both scales are chosen when the trained float
//! network is converted (see `quantise` in trainer/train.py) and stored in the file.
//!
//! SIMD: the loops over the hidden values are written as plain Rust that the
//! compiler turns into vector instructions. Each one is compiled three times,
//! for AVX-512, AVX2 and the baseline, and the fastest the CPU has is picked
//! when the network is loaded (see `Simd`), so one binary runs everywhere.
//! All three give exactly the same numbers: integer arithmetic, same order.
//!
//! origin: algorithm — the NNUE idea (Yu Nasu, 2018) and perspective inputs.
//! The sizes, scales and file format here are our own.

use crate::board::Board;
use crate::piece::{Color, Piece};

/// Inputs per point of view: 2 owners × 6 kinds × 64 squares.
/// origin: derived — every piece on every square.
pub const INPUTS: usize = 768;

/// Marks the start of a network file, then the format version: 1 has one
/// output layer, 2 adds output buckets (a count in the header, then one
/// output layer per bucket).
const MAGIC: &[u8; 4] = b"SBNN";
const VERSION_ONE_OUTPUT: u32 = 1;
const VERSION_BUCKETS: u32 = 2;

/// Most output buckets a file may have: one per piece count (2..=32).
/// origin: derived — there are only 31 different piece counts.
const MAX_BUCKETS: usize = 31;

/// A trained network, in the integer form the engine runs.
#[derive(Debug, Clone, PartialEq)]
pub struct Network {
    pub hidden: usize,
    /// Scale of the first layer: an accumulator value of `qa` means 1.0.
    pub qa: i32,
    /// Scale of the output weights.
    pub qb: i32,
    /// First layer, `INPUTS × hidden`: the column for input `i` starts at `i * hidden`.
    pub w1: Vec<i16>,
    pub b1: Vec<i16>,
    /// Output buckets: each has its own output layer, picked by how many
    /// pieces are on the board (`bucket`), so the opening and the endgame
    /// can weigh the same hidden values differently. 1 = a single output.
    pub buckets: usize,
    /// Output weights, `2 * hidden` per bucket: `hidden` for our side's
    /// values, then `hidden` for theirs.
    pub w2: Vec<i16>,
    /// Output bias per bucket, already scaled by `qa * qb`.
    pub b2: Vec<i64>,
    /// The vector instructions used, picked for this CPU when loaded.
    simd: Simd,
    /// Whether the output sum can be kept in 32-bit lanes without overflow
    /// (true for any trained net so far); if not, a slower 64-bit sum is used.
    dot_fits_i32: bool,
}

/// Which compiled copy of the vector loops to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Simd {
    Base,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Simd {
    /// The best this CPU supports.
    pub fn detect() -> Simd {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
            {
                return Simd::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") {
                return Simd::Avx2;
            }
        }
        Simd::Base
    }

    /// Every variant this CPU can run, best first (for tests).
    #[cfg(test)]
    pub fn available() -> Vec<Simd> {
        let mut all = vec![Simd::Base];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                all.push(Simd::Avx2);
            }
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
            {
                all.push(Simd::Avx512);
            }
        }
        all
    }

    pub fn name(self) -> &'static str {
        match self {
            Simd::Base => "no AVX",
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 => "AVX2",
            #[cfg(target_arch = "x86_64")]
            Simd::Avx512 => "AVX-512",
        }
    }
}

/// Lanes in the output sum: 16 × 32-bit = one AVX-512 register, two AVX2 ones.
/// origin: derived — the widest register we compile for.
const LANES: usize = 16;

// The loops, each compiled once per instruction set. `#[inline(always)]` puts
// the body inside each wrapper below, where it is compiled with that wrapper's
// target features.

/// `dst = src - sub + add`, one pass (most moves: one piece off, one on).
/// Wrapping arithmetic: the result is exact as long as the final values fit
/// in `i16`, whatever the order, so intermediate sums can't go wrong.
#[inline(always)]
fn fused_body(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    for (((d, &s), &x), &y) in dst.iter_mut().zip(src).zip(sub).zip(add) {
        *d = s.wrapping_sub(x).wrapping_add(y);
    }
}

#[inline(always)]
fn add_body(dst: &mut [i16], column: &[i16]) {
    for (d, &c) in dst.iter_mut().zip(column) {
        *d = d.wrapping_add(c);
    }
}

#[inline(always)]
fn sub_body(dst: &mut [i16], column: &[i16]) {
    for (d, &c) in dst.iter_mut().zip(column) {
        *d = d.wrapping_sub(c);
    }
}

/// `sum(clamp(v, 0, qa) * w)` in `LANES` 32-bit partial sums, added up at the
/// end in 64 bits. Only used when `dot_fits_i32` says no lane can overflow.
#[inline(always)]
fn dot_body(values: &[i16], weights: &[i16], qa: i16) -> i64 {
    let mut lanes = [0i32; LANES];
    let (v_chunks, v_rest) = values.as_chunks::<LANES>();
    let (w_chunks, w_rest) = weights.as_chunks::<LANES>();
    for (v, w) in v_chunks.iter().zip(w_chunks) {
        for k in 0..LANES {
            lanes[k] += i32::from(v[k].clamp(0, qa)) * i32::from(w[k]);
        }
    }
    let mut sum: i64 = lanes.iter().map(|&x| i64::from(x)).sum();
    for (&v, &w) in v_rest.iter().zip(w_rest) {
        sum += i64::from(v.clamp(0, qa)) * i64::from(w);
    }
    sum
}

/// The same sum, all in 64 bits: always exact, slower.
fn dot_exact(values: &[i16], weights: &[i16], qa: i16) -> i64 {
    values
        .iter()
        .zip(weights)
        .map(|(&v, &w)| i64::from(v.clamp(0, qa)) * i64::from(w))
        .sum()
}

mod base {
    pub fn fused(d: &mut [i16], s: &[i16], x: &[i16], y: &[i16]) {
        super::fused_body(d, s, x, y)
    }
    pub fn add(d: &mut [i16], c: &[i16]) {
        super::add_body(d, c)
    }
    pub fn sub(d: &mut [i16], c: &[i16]) {
        super::sub_body(d, c)
    }
    pub fn dot(v: &[i16], w: &[i16], qa: i16) -> i64 {
        super::dot_body(v, w, qa)
    }
}

/// The same four functions, compiled with extra CPU features. Calling one is
/// `unsafe`: the CPU must have those features (`Simd::detect` checks).
#[cfg(target_arch = "x86_64")]
macro_rules! compiled_for {
    ($features:literal, $name:ident) => {
        mod $name {
            #[target_feature(enable = $features)]
            pub fn fused(d: &mut [i16], s: &[i16], x: &[i16], y: &[i16]) {
                super::fused_body(d, s, x, y)
            }
            #[target_feature(enable = $features)]
            pub fn add(d: &mut [i16], c: &[i16]) {
                super::add_body(d, c)
            }
            #[target_feature(enable = $features)]
            pub fn sub(d: &mut [i16], c: &[i16]) {
                super::sub_body(d, c)
            }
            #[target_feature(enable = $features)]
            pub fn dot(v: &[i16], w: &[i16], qa: i16) -> i64 {
                super::dot_body(v, w, qa)
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
compiled_for!("avx2", avx2);
#[cfg(target_arch = "x86_64")]
compiled_for!("avx512f,avx512bw", avx512);

/// Calls `$f` from the copy compiled for `$simd`.
macro_rules! dispatch {
    ($simd:expr, $f:ident($($arg:expr),*)) => {
        match $simd {
            Simd::Base => base::$f($($arg),*),
            // SAFETY: `Simd::detect` only picks these when the CPU has the
            // features, and `Network` only stores what `detect` (or, in tests,
            // `available`) returned.
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 => unsafe { avx2::$f($($arg),*) },
            #[cfg(target_arch = "x86_64")]
            Simd::Avx512 => unsafe { avx512::$f($($arg),*) },
        }
    };
}

/// The input for a piece of `owner`'s, of `kind` (0..6), on `square`, seen
/// from `view`'s side: each side sees the board as if it were White, so the
/// same knowledge serves both colours.
pub fn input(view: Color, owner: Color, kind: usize, square: usize) -> usize {
    let theirs = usize::from(owner != view);
    let square = match view {
        Color::White => square,
        Color::Black => square ^ 56, // mirror the ranks
    };
    theirs * 384 + kind * 64 + square
}

/// The inputs that are on in `board`, from `view`'s side.
pub fn active_inputs(board: &Board, view: Color) -> impl Iterator<Item = usize> + '_ {
    board
        .grid
        .iter()
        .enumerate()
        .filter_map(move |(square, p)| p.map(|p| input(view, p.color, p.kind.index(), square)))
}

impl Network {
    /// Both accumulators for `board`, summed from scratch: White's view in
    /// `acc[..hidden]`, Black's in `acc[hidden..]`.
    pub fn refresh(&self, board: &Board, acc: &mut [i16]) {
        let (white, black) = acc.split_at_mut(self.hidden);
        for (view, half) in [(Color::White, white), (Color::Black, black)] {
            half.copy_from_slice(&self.b1);
            for i in active_inputs(board, view) {
                dispatch!(self.simd, add(half, self.column(i)));
            }
        }
    }

    /// `child`'s accumulators from `parent`'s, changing only the squares
    /// whose piece differs between the two boards (2 for most moves, 3 for en
    /// passant, 4 for castling). `parent` is the squares before the move: the
    /// search plays moves on one board, so only a copy of them is left.
    /// Pieces are removed before others are added, so no partial sum has more
    /// pieces than a real position.
    pub fn update(
        &self,
        parent: &[Option<Piece>; 64],
        parent_acc: &[i16],
        child: &Board,
        child_acc: &mut [i16],
    ) {
        // The pieces taken off and put on (at most 4 squares change: castling).
        let mut removed = [(Color::White, 0, 0); 4];
        let mut added = [(Color::White, 0, 0); 4];
        let (mut n_removed, mut n_added) = (0, 0);
        for s in 0..64 {
            if parent[s] != child.grid[s] {
                if let Some(p) = parent[s] {
                    removed[n_removed] = (p.color, p.kind.index(), s);
                    n_removed += 1;
                }
                if let Some(p) = child.grid[s] {
                    added[n_added] = (p.color, p.kind.index(), s);
                    n_added += 1;
                }
            }
        }
        let (src_white, src_black) = parent_acc.split_at(self.hidden);
        let (white, black) = child_acc.split_at_mut(self.hidden);
        for (view, src, dst) in [
            (Color::White, src_white, white),
            (Color::Black, src_black, black),
        ] {
            let column = |&(owner, kind, square): &(Color, usize, usize)| {
                self.column(input(view, owner, kind, square))
            };
            let (subs, adds) = (&removed[..n_removed], &added[..n_added]);
            // The first piece off and the first on in one pass over the values,
            // then any others (captures, castling, en passant) in place.
            let (subs, adds) = match (subs, adds) {
                ([sub, subs @ ..], [add, adds @ ..]) => {
                    dispatch!(self.simd, fused(dst, src, column(sub), column(add)));
                    (subs, adds)
                }
                _ => {
                    dst.copy_from_slice(src);
                    (subs, adds)
                }
            };
            for piece in subs {
                dispatch!(self.simd, sub(dst, column(piece)));
            }
            for piece in adds {
                dispatch!(self.simd, add(dst, column(piece)));
            }
        }
    }

    /// The first-layer weights for `input`.
    fn column(&self, input: usize) -> &[i16] {
        &self.w1[input * self.hidden..(input + 1) * self.hidden]
    }

    /// The output bucket for a position with `pieces` pieces on the board
    /// (kings included): the 32 counts split evenly, fewest pieces first.
    /// With 8 buckets: 2–4 pieces → 0, 5–8 → 1, ..., 29–32 → 7.
    pub fn bucket(&self, pieces: u32) -> usize {
        ((pieces.max(1) as usize - 1) * self.buckets / 32).min(self.buckets - 1)
    }

    /// The evaluation in centipawns for `side` (the side to move), from both
    /// accumulators; `pieces` (on the board, kings included) picks the
    /// output bucket.
    pub fn evaluate(&self, acc: &[i16], side: Color, pieces: u32) -> i32 {
        let (white, black) = acc.split_at(self.hidden);
        let (ours, theirs) = match side {
            Color::White => (white, black),
            Color::Black => (black, white),
        };
        let qa = self.qa as i16;
        let bucket = self.bucket(pieces);
        let w2 = &self.w2[bucket * 2 * self.hidden..][..2 * self.hidden];
        let (w_ours, w_theirs) = w2.split_at(self.hidden);
        let mut sum = self.b2[bucket];
        for (values, weights) in [(ours, w_ours), (theirs, w_theirs)] {
            sum += if self.dot_fits_i32 {
                dispatch!(self.simd, dot(values, weights, qa))
            } else {
                dot_exact(values, weights, qa)
            };
        }
        (sum / (i64::from(self.qa) * i64::from(self.qb))) as i32
    }

    /// The evaluation of `board` for the side to move, summed from scratch.
    /// Slow; the search uses accumulators instead.
    pub fn evaluate_board(&self, board: &Board) -> i32 {
        let mut acc = vec![0; 2 * self.hidden];
        self.refresh(board, &mut acc);
        self.evaluate(&acc, board.side, board.occupied().count_ones())
    }

    /// The file format: magic, version, hidden, qa, qb, (version 2 only:
    /// buckets,) then w1, b1, w2 as little-endian `i16`, then b2 as `i64`,
    /// one per bucket. A single-output net is written as version 1, so
    /// older engines still load it.
    /// (Files are written by trainer/train.py; this is for the tests.)
    #[cfg(test)]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        let version = if self.buckets == 1 {
            VERSION_ONE_OUTPUT
        } else {
            VERSION_BUCKETS
        };
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(self.hidden as u32).to_le_bytes());
        out.extend_from_slice(&self.qa.to_le_bytes());
        out.extend_from_slice(&self.qb.to_le_bytes());
        if version == VERSION_BUCKETS {
            out.extend_from_slice(&(self.buckets as u32).to_le_bytes());
        }
        for v in self.w1.iter().chain(&self.b1).chain(&self.w2) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for b in &self.b2 {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        let mut at = 0;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let part = bytes.get(at..at + n).ok_or("network file is too short")?;
            at += n;
            Ok(part)
        };
        if take(4)? != MAGIC {
            return Err("not a SoberChess network file".into());
        }
        let u32_at = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let version = u32_at(take(4)?);
        if version != VERSION_ONE_OUTPUT && version != VERSION_BUCKETS {
            return Err(format!(
                "network file version {version}, expected {VERSION_ONE_OUTPUT} or {VERSION_BUCKETS}"
            ));
        }
        let hidden = u32_at(take(4)?) as usize;
        let qa = u32_at(take(4)?) as i32;
        let qb = u32_at(take(4)?) as i32;
        let buckets = if version == VERSION_BUCKETS {
            u32_at(take(4)?) as usize
        } else {
            1
        };
        if hidden == 0
            || hidden > 4096
            || qa <= 0
            || qa > i32::from(i16::MAX)
            || qb <= 0
            || buckets == 0
            || buckets > MAX_BUCKETS
        {
            return Err("network file has a bad header".into());
        }
        let mut i16s = |n: usize| -> Result<Vec<i16>, String> {
            Ok(take(2 * n)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect())
        };
        let w1 = i16s(INPUTS * hidden)?;
        let b1 = i16s(hidden)?;
        let w2 = i16s(buckets * 2 * hidden)?;
        let b2 = (0..buckets)
            .map(|_| Ok(i64::from_le_bytes(take(8)?.try_into().unwrap())))
            .collect::<Result<Vec<i64>, String>>()?;
        if take(1).is_ok() {
            return Err("network file is too long".into());
        }
        Ok(Network::new(hidden, buckets, qa, qb, w1, b1, w2, b2))
    }

    /// A network from its parts, set up for this CPU.
    #[allow(clippy::too_many_arguments)] // the parts of the file, in its order
    pub fn new(
        hidden: usize,
        buckets: usize,
        qa: i32,
        qb: i32,
        w1: Vec<i16>,
        b1: Vec<i16>,
        w2: Vec<i16>,
        b2: Vec<i64>,
    ) -> Network {
        assert_eq!(w2.len(), buckets * 2 * hidden, "output weights per bucket");
        assert_eq!(b2.len(), buckets, "one output bias per bucket");
        // The largest a 32-bit lane can get: each lane adds up to
        // hidden / LANES products, each at most qa × the largest |output weight|.
        let largest_weight = w2
            .iter()
            .map(|w| i64::from(w.unsigned_abs()))
            .max()
            .unwrap_or(0);
        let per_lane = hidden.div_ceil(LANES) as i64;
        let dot_fits_i32 = per_lane * i64::from(qa) * largest_weight <= i64::from(i32::MAX);
        Network {
            hidden,
            qa,
            qb,
            w1,
            b1,
            buckets,
            w2,
            b2,
            simd: Simd::detect(),
            dot_fits_i32,
        }
    }

    /// The vector instructions this network uses.
    pub fn simd(&self) -> Simd {
        self.simd
    }

    pub fn load(path: &str) -> Result<Network, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("can't read {path}: {e}"))?;
        Network::from_bytes(&bytes)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::movegen::legal_moves;
    use crate::zobrist::split_mix;

    /// A network with random weights, small enough that no sum overflows.
    pub fn random_network(hidden: usize, seed: u64) -> Network {
        random_bucketed_network(hidden, 1, seed)
    }

    /// The same, with `buckets` output layers.
    pub fn random_bucketed_network(hidden: usize, buckets: usize, seed: u64) -> Network {
        let mut state = seed;
        let mut next = |range: i64| {
            let value;
            (state, value) = split_mix(state);
            ((value % (2 * range as u64 + 1)) as i64 - range) as i16
        };
        let w1 = (0..INPUTS * hidden).map(|_| next(40)).collect();
        let b1 = (0..hidden).map(|_| next(100)).collect();
        let w2 = (0..buckets * 2 * hidden).map(|_| next(64)).collect();
        let b2 = (0..buckets).map(|_| i64::from(next(1000))).collect();
        Network::new(hidden, buckets, 255, 64, w1, b1, w2, b2)
    }

    #[test]
    fn bucketed_file_round_trips_and_one_bucket_stays_version_1() {
        let net = random_bucketed_network(8, 8, 1);
        let bytes = net.to_bytes();
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(Network::from_bytes(&bytes).unwrap(), net);
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let single = random_network(8, 1).to_bytes();
        assert_eq!(u32::from_le_bytes(single[4..8].try_into().unwrap()), 1);
    }

    #[test]
    fn buckets_split_the_piece_counts_evenly() {
        let net = random_bucketed_network(8, 8, 1);
        let by_count: Vec<usize> = (2..=32).map(|n| net.bucket(n)).collect();
        assert_eq!(by_count[..3], [0, 0, 0]); // 2, 3, 4 pieces
        assert_eq!(by_count[3], 1); // 5 pieces
        assert_eq!(by_count[27..], [7, 7, 7, 7]); // 29..=32 pieces
        assert_eq!(random_network(8, 1).bucket(32), 0);
        assert_eq!(random_network(8, 1).bucket(2), 0);
    }

    /// Each bucket uses its own output layer: changing one bucket's weights
    /// changes only positions with that many pieces.
    #[test]
    fn each_bucket_has_its_own_output() {
        let net = random_bucketed_network(16, 8, 7);
        let start = Board::starting_position(); // 32 pieces: bucket 7
        let ending = Board::from_fen("8/5k2/8/3p4/8/2N5/1K6/8 w - - 0 1").unwrap(); // 4: bucket 0
        let mut changed = net.clone();
        changed.w2[..2 * 16].iter_mut().for_each(|w| *w = -*w); // bucket 0 only
        changed.b2[0] += 1000 * 255 * 64;
        assert_eq!(changed.evaluate_board(&start), net.evaluate_board(&start));
        assert_ne!(changed.evaluate_board(&ending), net.evaluate_board(&ending));
    }

    #[test]
    fn file_round_trips() {
        let net = random_network(8, 1);
        assert_eq!(Network::from_bytes(&net.to_bytes()).unwrap(), net);
        let bytes = net.to_bytes();
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(Network::from_bytes(b"nope").is_err());
    }

    /// Every instruction set this CPU has gives the same accumulators and
    /// evaluations as the plain code and the 64-bit sum, through random games
    /// (captures, castling, en passant, promotions). Sizes 16, 40 (not a
    /// multiple of the 16 lanes) and 256; output weights at the i16 limit, so
    /// the 32-bit lanes are pushed hard.
    #[test]
    fn every_simd_variant_gives_the_same_numbers() {
        for hidden in [16, 40, 256] {
            let mut reference = random_network(hidden, 11);
            reference
                .w2
                .iter_mut()
                .step_by(3)
                .for_each(|w| *w = i16::MAX);
            reference = Network::new(
                hidden,
                1,
                reference.qa,
                reference.qb,
                reference.w1,
                reference.b1,
                reference.w2,
                reference.b2,
            );
            assert!(reference.dot_fits_i32);
            reference.simd = Simd::Base;
            let mut exact = reference.clone();
            exact.dot_fits_i32 = false;
            for simd in Simd::available() {
                let mut net = reference.clone();
                net.simd = simd;
                let mut seed = 5;
                for _game in 0..10 {
                    let mut board = Board::starting_position();
                    let mut acc = vec![0; 2 * hidden];
                    net.refresh(&board, &mut acc);
                    for _ply in 0..150 {
                        let moves = legal_moves(&board);
                        if moves.is_empty() {
                            break;
                        }
                        let pick;
                        (seed, pick) = split_mix(seed);
                        let mut child = board.clone();
                        child.make_move(moves[pick as usize % moves.len()]);
                        let mut child_acc = vec![0; 2 * hidden];
                        net.update(&board.grid, &acc, &child, &mut child_acc);
                        let mut fresh = vec![0; 2 * hidden];
                        exact.refresh(&child, &mut fresh);
                        assert_eq!(child_acc, fresh, "{simd:?}, after {}", child.to_fen());
                        for side in [Color::White, Color::Black] {
                            let pieces = child.occupied().count_ones();
                            assert_eq!(
                                net.evaluate(&child_acc, side, pieces),
                                exact.evaluate(&fresh, side, pieces),
                                "{simd:?}, {}",
                                child.to_fen()
                            );
                        }
                        (board, acc) = (child, child_acc);
                    }
                }
            }
        }
    }

    #[test]
    fn a_sum_that_could_overflow_32_bits_uses_64() {
        let mut net = random_network(1024, 1);
        net.w2.iter_mut().for_each(|w| *w = i16::MAX);
        let net = Network::new(
            1024,
            1,
            i32::from(i16::MAX),
            64,
            net.w1,
            net.b1,
            net.w2,
            vec![0],
        );
        assert!(!net.dot_fits_i32);
        let acc = vec![i16::MAX; 2048];
        // 2 × 1024 × 32767 × 32767 / (32767 × 64): exact, no wrap-around.
        assert_eq!(net.evaluate(&acc, Color::White, 32), 2 * 1024 * 32767 / 64);
    }

    #[test]
    fn incremental_updates_match_a_refresh() {
        let net = random_network(16, 2);
        let mut seed = 3;
        for _game in 0..20 {
            let mut board = Board::starting_position();
            let mut acc = vec![0; 32];
            net.refresh(&board, &mut acc);
            for _ply in 0..120 {
                let moves = legal_moves(&board);
                if moves.is_empty() {
                    break;
                }
                let pick;
                (seed, pick) = split_mix(seed);
                let mut child = board.clone();
                child.make_move(moves[pick as usize % moves.len()]);
                let mut child_acc = vec![0; 32];
                net.update(&board.grid, &acc, &child, &mut child_acc);
                let mut fresh = vec![0; 32];
                net.refresh(&child, &mut fresh);
                assert_eq!(child_acc, fresh, "after {}", child.to_fen());
                (board, acc) = (child, child_acc);
            }
        }
    }

    #[test]
    fn colour_mirrored_positions_evaluate_the_same() {
        // The same position with colours swapped and the board flipped: the
        // side to move sees exactly the same thing, so the score must match.
        let net = random_network(16, 4);
        let pairs = [
            (
                "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3",
            ),
            (
                "8/5k2/8/3p4/8/2N5/1K6/8 w - - 0 1",
                "8/1k6/2n5/8/3P4/8/5K2/8 b - - 0 1",
            ),
        ];
        for (a, b) in pairs {
            let (a, b) = (Board::from_fen(a).unwrap(), Board::from_fen(b).unwrap());
            assert_eq!(net.evaluate_board(&a), net.evaluate_board(&b));
        }
    }
}
