//! Search limits from `go` and how much clock time to spend on a move.

use std::time::Duration;

use crate::piece::Color;

// ---------------------------------------------------------------------------
// Tuning parameters
// ---------------------------------------------------------------------------

/// Kept in reserve for GUI/OS latency, so we never lose on time. The UCI
/// option `Move Overhead` changes it.
/// origin: guess. Measured safe: no time losses in 438 games (scripts/timing.py).
pub const MOVE_OVERHEAD_MS: u64 = 30;
/// The largest `Move Overhead` accepted, in milliseconds.
/// origin: guess — far more than any real GUI or network needs.
pub const MAX_MOVE_OVERHEAD_MS: u64 = 5_000;
/// Assume this many moves remain when the GUI doesn't send `movestogo`.
/// origin: copied — folklore value found in many engines and tutorials.
const DEFAULT_MOVES_TO_GO: u64 = 30;
/// Share of the increment spent on each move, as a fraction (numerator/denominator).
/// origin: guess.
const INCREMENT_SHARE: (u64, u64) = (3, 4);
/// The hard limit (abort mid-search) is this many times the soft limit.
/// origin: guess. Too generous, see TODO.md.
const HARD_LIMIT_MULTIPLIER: u64 = 3;
/// Never plan to use more than 1/N of the remaining clock on one move.
/// origin: guess.
const MAX_CLOCK_FRACTION: u64 = 2;

// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u64>,
    pub infinite: bool,
    /// Milliseconds kept in reserve per move; `None` means MOVE_OVERHEAD_MS.
    /// Set from the `Move Overhead` option, not from `go`.
    pub move_overhead: Option<u64>,
}

impl Limits {
    /// Parses the arguments of a UCI `go` command. Unknown tokens are ignored.
    pub fn parse(args: &[&str]) -> Limits {
        let mut limits = Limits::default();
        let mut tokens = args.iter();
        while let Some(&token) = tokens.next() {
            let mut value = || tokens.next().and_then(|v| v.parse::<i64>().ok());
            match token {
                "depth" => limits.depth = value().map(|v| v as i32),
                "nodes" => limits.nodes = value().map(|v| v.max(0) as u64),
                "movetime" => limits.movetime = value().map(|v| v.max(0) as u64),
                // Clocks can be negative when a GUI lets a flag fall; treat as zero.
                "wtime" => limits.wtime = value().map(|v| v.max(0) as u64),
                "btime" => limits.btime = value().map(|v| v.max(0) as u64),
                "winc" => limits.winc = value().map(|v| v.max(0) as u64),
                "binc" => limits.binc = value().map(|v| v.max(0) as u64),
                // Some GUIs send `movestogo 0`; it means nothing, so treat it as
                // not sent. (Read as 1, it would plan half the clock for one move.)
                "movestogo" => limits.movestogo = value().filter(|&v| v > 0).map(|v| v as u64),
                "infinite" => limits.infinite = true,
                _ => {}
            }
        }
        limits
    }
}

/// `soft`: don't start another iteration after this. `hard`: abort the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeBudget {
    pub soft: Option<Duration>,
    pub hard: Option<Duration>,
}

impl TimeBudget {
    pub const UNLIMITED: TimeBudget = TimeBudget {
        soft: None,
        hard: None,
    };
}

pub fn plan(limits: &Limits, side: Color) -> TimeBudget {
    if limits.infinite {
        return TimeBudget::UNLIMITED;
    }
    let overhead = limits.move_overhead.unwrap_or(MOVE_OVERHEAD_MS);
    if let Some(movetime) = limits.movetime {
        let t = Duration::from_millis(movetime.saturating_sub(overhead).max(1));
        return TimeBudget {
            soft: Some(t),
            hard: Some(t),
        };
    }

    let (clock, increment) = match side {
        Color::White => (limits.wtime, limits.winc),
        Color::Black => (limits.btime, limits.binc),
    };
    let Some(clock) = clock else {
        return TimeBudget::UNLIMITED;
    };
    let increment = increment.unwrap_or(0);
    let moves_to_go = limits.movestogo.unwrap_or(DEFAULT_MOVES_TO_GO);

    let usable = clock.saturating_sub(overhead).max(1);
    let max_per_move = (usable / MAX_CLOCK_FRACTION).max(1);
    let soft = (usable / moves_to_go + increment * INCREMENT_SHARE.0 / INCREMENT_SHARE.1)
        .clamp(1, max_per_move);
    let hard = (soft * HARD_LIMIT_MULTIPLIER).clamp(soft, max_per_move);

    TimeBudget {
        soft: Some(Duration::from_millis(soft)),
        hard: Some(Duration::from_millis(hard)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_go_arguments() {
        let limits = Limits::parse(&[
            "wtime", "60000", "btime", "-5", "winc", "1000", "depth", "7",
        ]);
        assert_eq!(limits.wtime, Some(60_000));
        assert_eq!(limits.btime, Some(0));
        assert_eq!(limits.winc, Some(1_000));
        assert_eq!(limits.depth, Some(7));
        assert!(!limits.infinite);
    }

    #[test]
    fn movestogo_zero_counts_as_not_sent() {
        let zero = Limits::parse(&["wtime", "60000", "movestogo", "0"]);
        assert_eq!(zero.movestogo, None);
        let budget = plan(&zero, Color::White);
        assert_eq!(
            budget,
            plan(&Limits::parse(&["wtime", "60000"]), Color::White)
        );
        // Planned: 60 s less overhead, over 30 moves; not half the clock.
        assert!(budget.soft.unwrap() < Duration::from_secs(3), "{budget:?}");
    }

    #[test]
    fn move_overhead_is_kept_in_reserve() {
        let limits = |overhead| Limits {
            wtime: Some(10_000),
            move_overhead: overhead,
            ..Limits::default()
        };
        let default = plan(&limits(None), Color::White);
        let large = plan(&limits(Some(1_000)), Color::White);
        assert_eq!(default, plan(&limits(Some(MOVE_OVERHEAD_MS)), Color::White));
        assert!(large.soft < default.soft && large.hard < default.hard);
        // With all the clock reserved, still at least a millisecond.
        let all = plan(&limits(Some(20_000)), Color::White);
        assert_eq!(all.hard, Some(Duration::from_millis(1)));
    }

    #[test]
    fn budget_stays_within_clock() {
        for clock in [0, 10, 100, 1_000, 60_000, 3_600_000] {
            let limits = Limits {
                wtime: Some(clock),
                winc: Some(2_000),
                ..Limits::default()
            };
            let budget = plan(&limits, Color::White);
            let hard = budget.hard.unwrap().as_millis() as u64;
            let soft = budget.soft.unwrap().as_millis() as u64;
            assert!(soft <= hard);
            assert!(
                hard <= clock.max(MOVE_OVERHEAD_MS + 2) / 2,
                "clock {clock} hard {hard}"
            );
        }
    }

    #[test]
    fn depth_only_is_unlimited_time() {
        let limits = Limits::parse(&["depth", "5"]);
        assert_eq!(plan(&limits, Color::Black), TimeBudget::UNLIMITED);
    }
}
