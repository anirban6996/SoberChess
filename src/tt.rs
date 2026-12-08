//! Transposition table: a hash map from position to what an earlier search found,
//! so the same position reached by a different move order isn't searched twice.

use crate::moves::Move;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The score is exact (a PV node).
    Exact,
    /// The real score is at least this (the search failed high / beta cutoff).
    Lower,
    /// The real score is at most this (no move beat alpha).
    Upper,
}

#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub key: u64,
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth: i32,
    pub bound: Bound,
}

pub struct TranspositionTable {
    entries: Vec<Option<Entry>>,
}

impl TranspositionTable {
    pub fn new(megabytes: usize) -> TranspositionTable {
        let bytes = megabytes.max(1) * 1024 * 1024;
        let fit = bytes / std::mem::size_of::<Option<Entry>>();
        // Power of two so the index is a cheap bit mask.
        let count = if fit.is_power_of_two() {
            fit
        } else {
            fit.next_power_of_two() / 2
        };
        TranspositionTable {
            entries: vec![None; count],
        }
    }

    fn index(&self, key: u64) -> usize {
        (key as usize) & (self.entries.len() - 1)
    }

    pub fn probe(&self, key: u64) -> Option<Entry> {
        self.entries[self.index(key)].filter(|e| e.key == key)
    }

    /// Always-replace scheme, except that a move from an earlier search of the
    /// same position is kept when the new result has none.
    pub fn store(
        &mut self,
        key: u64,
        depth: i32,
        score: i32,
        bound: Bound,
        best_move: Option<Move>,
    ) {
        let index = self.index(key);
        let best_move = best_move.or_else(|| self.probe(key).and_then(|e| e.best_move));
        self.entries[index] = Some(Entry {
            key,
            best_move,
            score,
            depth,
            bound,
        });
    }

    pub fn clear(&mut self) {
        self.entries.fill(None);
    }

    /// Approximate fill rate in permille, for UCI's `hashfull`.
    pub fn hashfull(&self) -> usize {
        let sample = self.entries.len().min(1000);
        self.entries[..sample]
            .iter()
            .filter(|e| e.is_some())
            .count()
            * 1000
            / sample
    }
}
