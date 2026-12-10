//! Transposition table: a hash map from position to what an earlier search found,
//! so the same position reached by a different move order isn't searched twice.
//!
//! Shared by every search thread (Lazy SMP, see uci.rs) without a lock. Each
//! slot is two atomic 64-bit words: `data` (move, score, depth, bound packed
//! together) and `check` = `key ^ data`. A thread can read a slot while another
//! is halfway through writing it and get the new `data` with the old `check`;
//! then `check ^ data` isn't the key, and the slot counts as empty. That's the
//! "lockless hashing" trick of Hyatt and Mann: rare torn entries are thrown
//! away instead of prevented. Every access is a plain atomic load or store, so
//! this is safe Rust: the race is allowed, but it's visible in the types.
//!
//! origin: algorithm — the XOR check is the published technique; the bit
//! layout below is our own.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::moves::{Move, MoveFlag};
use crate::piece::PieceType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The score is exact (a PV node).
    Exact,
    /// The real score is at least this (the search failed high / beta cutoff).
    Lower,
    /// The real score is at most this (no move beat alpha).
    Upper,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub key: u64,
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth: i32,
    pub bound: Bound,
}

// How an entry is packed into one u64 (bit 0 is the lowest):
//   0..16   move: from (6 bits), to (6), kind (4)
//   16..32  score, as i16
//   32..40  depth, as i8
//   40..42  bound
//   42      the move field holds a move
//   43      the slot is in use
//   44..50  the search (generation) that stored it, modulo 64
const SCORE_SHIFT: u32 = 16;
const DEPTH_SHIFT: u32 = 32;
const BOUND_SHIFT: u32 = 40;
const HAS_MOVE: u64 = 1 << 42;
const OCCUPIED: u64 = 1 << 43;
const GENERATION_SHIFT: u32 = 44;
const GENERATION_MASK: u64 = 63;

/// A new result for a different position replaces an entry from the current
/// search only if it's at most this many plies shallower.
/// origin: guess. To be tuned by SPRT.
const REPLACE_DEPTH_SLACK: i32 = 2;

struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

pub struct TranspositionTable {
    slots: Box<[Slot]>,
    /// Counts searches (modulo 64), so entries left by earlier searches can
    /// be told apart and replaced first.
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(megabytes: usize) -> TranspositionTable {
        let bytes = megabytes.max(1) * 1024 * 1024;
        let fit = bytes / std::mem::size_of::<Slot>();
        // Power of two so the index is a cheap bit mask.
        let count = if fit.is_power_of_two() {
            fit
        } else {
            fit.next_power_of_two() / 2
        };
        TranspositionTable {
            slots: (0..count)
                .map(|_| Slot {
                    check: AtomicU64::new(0),
                    data: AtomicU64::new(0),
                })
                .collect(),
            generation: AtomicU8::new(0),
        }
    }

    /// Called once at the start of every search (by the main thread only).
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed) as u64 & GENERATION_MASK
    }

    fn slot(&self, key: u64) -> &Slot {
        &self.slots[(key as usize) & (self.slots.len() - 1)]
    }

    pub fn probe(&self, key: u64) -> Option<Entry> {
        let slot = self.slot(key);
        // Relaxed is enough: the XOR check catches a slot torn by another thread.
        let data = slot.data.load(Ordering::Relaxed);
        let check = slot.check.load(Ordering::Relaxed);
        if data & OCCUPIED == 0 || check ^ data != key {
            return None;
        }
        Some(unpack(key, data))
    }

    /// Which result to keep when two positions share a slot: the new one,
    /// unless the old one is from this search, about another position, and
    /// clearly deeper (so it saved more work) and the new one isn't exact.
    /// The same position is always updated, keeping its old move when the new
    /// result has none.
    pub fn store(&self, key: u64, depth: i32, score: i32, bound: Bound, best_move: Option<Move>) {
        let slot = self.slot(key);
        let old = slot.data.load(Ordering::Relaxed);
        let same_position = old & OCCUPIED != 0 && slot.check.load(Ordering::Relaxed) ^ old == key;
        let generation = self.generation();
        if !same_position
            && old & OCCUPIED != 0
            && (old >> GENERATION_SHIFT) & GENERATION_MASK == generation
            && bound != Bound::Exact
            && depth + REPLACE_DEPTH_SLACK < unpack(key, old).depth
        {
            return;
        }
        let best_move =
            best_move.or_else(|| same_position.then(|| unpack(key, old).best_move).flatten());
        let data = pack(depth, score, bound, best_move) | generation << GENERATION_SHIFT;
        slot.data.store(data, Ordering::Relaxed);
        slot.check.store(key ^ data, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for slot in self.slots.iter() {
            slot.data.store(0, Ordering::Relaxed);
            slot.check.store(0, Ordering::Relaxed);
        }
    }

    /// Approximate fill rate in permille, for UCI's `hashfull`.
    pub fn hashfull(&self) -> usize {
        let sample = self.slots.len().min(1000);
        self.slots[..sample]
            .iter()
            .filter(|s| s.data.load(Ordering::Relaxed) & OCCUPIED != 0)
            .count()
            * 1000
            / sample
    }
}

fn pack(depth: i32, score: i32, bound: Bound, best_move: Option<Move>) -> u64 {
    // Scores stay within ±INFINITY (32,000), which fits. A check extension at
    // the deepest iteration could push depth to 128, one past i8: clamp it.
    debug_assert!(
        i16::try_from(score).is_ok(),
        "score {score} doesn't fit in i16"
    );
    let depth = depth.clamp(i8::MIN as i32, i8::MAX as i32);
    let bound = match bound {
        Bound::Exact => 0,
        Bound::Lower => 1,
        Bound::Upper => 2,
    };
    let mut data = OCCUPIED
        | (score as i16 as u16 as u64) << SCORE_SHIFT
        | (depth as i8 as u8 as u64) << DEPTH_SHIFT
        | bound << BOUND_SHIFT;
    if let Some(m) = best_move {
        data |= HAS_MOVE | pack_move(m) as u64;
    }
    data
}

fn unpack(key: u64, data: u64) -> Entry {
    Entry {
        key,
        best_move: (data & HAS_MOVE != 0).then(|| unpack_move(data as u16)),
        score: (data >> SCORE_SHIFT) as u16 as i16 as i32,
        depth: (data >> DEPTH_SHIFT) as u8 as i8 as i32,
        bound: match (data >> BOUND_SHIFT) & 3 {
            0 => Bound::Exact,
            1 => Bound::Lower,
            _ => Bound::Upper,
        },
    }
}

/// from (6 bits) | to (6 bits) << 6 | kind (4 bits) << 12.
fn pack_move(m: Move) -> u16 {
    let kind = match m.flag {
        MoveFlag::Quiet => 0,
        MoveFlag::Capture => 1,
        MoveFlag::DoublePawnPush => 2,
        MoveFlag::EnPassant => 3,
        MoveFlag::KingsideCastle => 4,
        MoveFlag::QueensideCastle => 5,
        MoveFlag::Promotion(PieceType::Knight) => 6,
        MoveFlag::Promotion(PieceType::Bishop) => 7,
        MoveFlag::Promotion(PieceType::Rook) => 8,
        MoveFlag::Promotion(_) => 9,
    };
    m.from as u16 | (m.to as u16) << 6 | kind << 12
}

fn unpack_move(bits: u16) -> Move {
    let flag = match bits >> 12 {
        0 => MoveFlag::Quiet,
        1 => MoveFlag::Capture,
        2 => MoveFlag::DoublePawnPush,
        3 => MoveFlag::EnPassant,
        4 => MoveFlag::KingsideCastle,
        5 => MoveFlag::QueensideCastle,
        6 => MoveFlag::Promotion(PieceType::Knight),
        7 => MoveFlag::Promotion(PieceType::Bishop),
        8 => MoveFlag::Promotion(PieceType::Rook),
        _ => MoveFlag::Promotion(PieceType::Queen),
    };
    Move::new((bits & 63) as usize, ((bits >> 6) & 63) as usize, flag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_entries_survive_shallow_ones_until_the_next_search() {
        let tt = TranspositionTable::new(1);
        let slots = tt.slots.len() as u64;
        let (a, b) = (5, 5 + slots); // different positions, same slot
        tt.new_search();
        tt.store(a, 10, 50, Bound::Lower, None);
        // Shallower, not exact: the deep entry stays.
        tt.store(b, 3, 70, Bound::Upper, None);
        assert_eq!(tt.probe(a).map(|e| e.depth), Some(10));
        assert_eq!(tt.probe(b), None);
        // Within the slack: replaced.
        tt.store(b, 8, 70, Bound::Upper, None);
        assert_eq!(tt.probe(b).map(|e| e.depth), Some(8));
        // The same position is always updated, even shallower.
        tt.store(b, 1, 20, Bound::Lower, None);
        assert_eq!(tt.probe(b).map(|e| (e.depth, e.score)), Some((1, 20)));
        // An exact result always goes in.
        tt.store(a, 10, 50, Bound::Lower, None);
        tt.store(b, 0, 5, Bound::Exact, None);
        assert_eq!(tt.probe(b).map(|e| e.bound), Some(Bound::Exact));
        // In the next search, the old deep entry gives way.
        tt.store(a, 20, 50, Bound::Lower, None);
        tt.new_search();
        tt.store(b, 1, 5, Bound::Upper, None);
        assert_eq!(tt.probe(b).map(|e| e.depth), Some(1));
    }

    #[test]
    fn entries_round_trip() {
        let tt = TranspositionTable::new(1);
        let moves = [
            None,
            Some(Move::new(12, 28, MoveFlag::DoublePawnPush)),
            Some(Move::new(63, 0, MoveFlag::Capture)),
            Some(Move::new(8, 0, MoveFlag::Promotion(PieceType::Knight))),
            Some(Move::new(55, 63, MoveFlag::Promotion(PieceType::Queen))),
            Some(Move::new(60, 62, MoveFlag::KingsideCastle)),
        ];
        for (i, m) in moves.into_iter().enumerate() {
            for (score, depth, bound) in [
                (0, 0, Bound::Exact),
                (-31_000, 127, Bound::Upper),
                (32_000, -1, Bound::Lower),
            ] {
                let key = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1);
                tt.store(key, depth, score, bound, m);
                let e = tt.probe(key).expect("just stored");
                assert_eq!(
                    (e.score, e.depth, e.bound, e.key),
                    (score, depth, bound, key)
                );
                if m.is_some() {
                    assert_eq!(e.best_move, m);
                }
            }
        }
    }

    #[test]
    fn other_keys_miss() {
        let tt = TranspositionTable::new(1);
        tt.store(42, 3, 10, Bound::Exact, None);
        assert!(tt.probe(42).is_some());
        // Same slot (same low bits), different key.
        assert!(tt.probe(42 | 1 << 60).is_none());
        tt.clear();
        assert!(tt.probe(42).is_none());
    }

    #[test]
    fn torn_slot_reads_as_empty() {
        let tt = TranspositionTable::new(1);
        tt.store(7, 5, 100, Bound::Exact, None);
        // Simulate another thread having written only half of a new entry.
        let slot = tt.slot(7);
        slot.data
            .store(pack(9, -50, Bound::Lower, None), Ordering::Relaxed);
        assert!(tt.probe(7).is_none());
    }

    #[test]
    fn many_threads_never_read_a_torn_entry() {
        // Writers store entries whose score equals depth * 100; a reader that
        // ever sees a mismatched pair has read a torn entry.
        let tt = TranspositionTable::new(1);
        std::thread::scope(|s| {
            for t in 0..4 {
                let tt = &tt;
                s.spawn(move || {
                    for i in 0..200_000u64 {
                        let key = (i % 64) | (t << 40);
                        let depth = (i % 100) as i32;
                        tt.store(key, depth, depth * 100, Bound::Exact, None);
                        if let Some(e) = tt.probe(key ^ (1 << 40)) {
                            assert_eq!(e.score, e.depth * 100);
                        }
                    }
                });
            }
        });
    }
}
