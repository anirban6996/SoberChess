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
//! origin: algorithm — the NNUE idea (Yu Nasu, 2018) and perspective inputs.
//! The sizes, scales and file format here are our own.

use crate::board::Board;
use crate::piece::{Color, Piece};

/// Inputs per point of view: 2 owners × 6 kinds × 64 squares.
/// origin: derived — every piece on every square.
pub const INPUTS: usize = 768;

/// Marks the start of a network file, then the format version.
const MAGIC: &[u8; 4] = b"SBNN";
const VERSION: u32 = 1;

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
    /// Output weights: `hidden` for our side's values, then `hidden` for theirs.
    pub w2: Vec<i16>,
    /// Output bias, already scaled by `qa * qb`.
    pub b2: i64,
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
                self.add(half, i);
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
        child_acc.copy_from_slice(parent_acc);
        let changed = || (0..64).filter(|&s| parent[s] != child.grid[s]);
        let (white, black) = child_acc.split_at_mut(self.hidden);
        for (view, half) in [(Color::White, white), (Color::Black, black)] {
            for s in changed() {
                if let Some(p) = parent[s] {
                    self.sub(half, input(view, p.color, p.kind.index(), s));
                }
            }
            for s in changed() {
                if let Some(p) = child.grid[s] {
                    self.add(half, input(view, p.color, p.kind.index(), s));
                }
            }
        }
    }

    fn add(&self, half: &mut [i16], input: usize) {
        let column = &self.w1[input * self.hidden..(input + 1) * self.hidden];
        for (a, w) in half.iter_mut().zip(column) {
            *a += w;
        }
    }

    fn sub(&self, half: &mut [i16], input: usize) {
        let column = &self.w1[input * self.hidden..(input + 1) * self.hidden];
        for (a, w) in half.iter_mut().zip(column) {
            *a -= w;
        }
    }

    /// The evaluation in centipawns for `side` (the side to move), from both
    /// accumulators.
    pub fn evaluate(&self, acc: &[i16], side: Color) -> i32 {
        let (white, black) = acc.split_at(self.hidden);
        let (ours, theirs) = match side {
            Color::White => (white, black),
            Color::Black => (black, white),
        };
        let qa = self.qa as i16;
        let (w_ours, w_theirs) = self.w2.split_at(self.hidden);
        let mut sum = self.b2;
        for (values, weights) in [(ours, w_ours), (theirs, w_theirs)] {
            sum += values
                .iter()
                .zip(weights)
                .map(|(&v, &w)| i64::from(v.clamp(0, qa)) * i64::from(w))
                .sum::<i64>();
        }
        (sum / (i64::from(self.qa) * i64::from(self.qb))) as i32
    }

    /// The evaluation of `board` for the side to move, summed from scratch.
    /// Slow; the search uses accumulators instead.
    pub fn evaluate_board(&self, board: &Board) -> i32 {
        let mut acc = vec![0; 2 * self.hidden];
        self.refresh(board, &mut acc);
        self.evaluate(&acc, board.side)
    }

    /// The file format: magic, version, hidden, qa, qb, then w1, b1, w2 as
    /// little-endian `i16`, then b2 as `i64`.
    /// (Files are written by trainer/train.py; this is for the tests.)
    #[cfg(test)]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.hidden as u32).to_le_bytes());
        out.extend_from_slice(&self.qa.to_le_bytes());
        out.extend_from_slice(&self.qb.to_le_bytes());
        for v in self.w1.iter().chain(&self.b1).chain(&self.w2) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.b2.to_le_bytes());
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
        if version != VERSION {
            return Err(format!(
                "network file version {version}, expected {VERSION}"
            ));
        }
        let hidden = u32_at(take(4)?) as usize;
        let qa = u32_at(take(4)?) as i32;
        let qb = u32_at(take(4)?) as i32;
        if hidden == 0 || hidden > 4096 || qa <= 0 || qa > i32::from(i16::MAX) || qb <= 0 {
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
        let w2 = i16s(2 * hidden)?;
        let b2 = i64::from_le_bytes(take(8)?.try_into().unwrap());
        if take(1).is_ok() {
            return Err("network file is too long".into());
        }
        Ok(Network {
            hidden,
            qa,
            qb,
            w1,
            b1,
            w2,
            b2,
        })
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
        let mut state = seed;
        let mut next = |range: i64| {
            let value;
            (state, value) = split_mix(state);
            ((value % (2 * range as u64 + 1)) as i64 - range) as i16
        };
        Network {
            hidden,
            qa: 255,
            qb: 64,
            w1: (0..INPUTS * hidden).map(|_| next(40)).collect(),
            b1: (0..hidden).map(|_| next(100)).collect(),
            w2: (0..2 * hidden).map(|_| next(64)).collect(),
            b2: i64::from(next(1000)),
        }
    }

    #[test]
    fn file_round_trips() {
        let net = random_network(8, 1);
        assert_eq!(Network::from_bytes(&net.to_bytes()).unwrap(), net);
        let bytes = net.to_bytes();
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(Network::from_bytes(b"nope").is_err());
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
