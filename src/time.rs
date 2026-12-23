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
/// The hard limit (abort mid-search) is this many times the basic plan.
/// At 3, 6.4% of moves in 5,599 SPRT games (v2.1 match, 8+0.08 and 40+0.4)
/// ran all the way to it, on depths that then didn't finish. Replaying the
/// time rules over the depths measured on 2,000 positions from our games
/// (docs/TIME-V3.md), 2 finishes deeper searches than 3 in the same total time,
/// and it caps any one move at 2 plans instead of 3.
/// origin: measured — that replay; the SPRT decides.
const HARD_LIMIT_MULTIPLIER: u64 = 2;
/// How much larger the target for the next-iteration rule is than the basic
/// plan. The rule stops early whenever the next iteration wouldn't finish in
/// time, so on average it uses well under its target: in 1,257 games at 8+0.08
/// it used 136 ms a move where the old rule (start anything before `soft`)
/// used 221 ms, and it ended games with 4.9 s of 8 s unused. Planning
/// 221 / 136 = 1.6 times as much spends the clock again, without the wasted,
/// unfinished iterations. The hard limit stays based on the basic plan.
/// origin: measured — those SPRT games (TODO.md, time management), as a
/// fraction (numerator / denominator).
const PREDICTED_PLAN_SCALE: (u64, u64) = (8, 5);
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
    /// `go mate N`: look for a mate in at most N moves (search 2N plies).
    pub mate: Option<u32>,
    /// `go searchmoves m1 m2 ...`: only these root moves (UCI text).
    pub searchmoves: Vec<String>,
}

impl Limits {
    /// Parses the arguments of a UCI `go` command. Unknown tokens are ignored.
    pub fn parse(args: &[&str]) -> Limits {
        let mut limits = Limits::default();
        let mut tokens = args.iter().peekable();
        while let Some(&token) = tokens.next() {
            if token == "searchmoves" {
                // Every following token that looks like a move.
                while let Some(&&m) = tokens.peek() {
                    let b = m.as_bytes();
                    let square =
                        |f: u8, r: u8| (b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r);
                    if !(4..=5).contains(&b.len()) || !square(b[0], b[1]) || !square(b[2], b[3]) {
                        break;
                    }
                    limits.searchmoves.push(m.to_string());
                    tokens.next();
                }
                continue;
            }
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
                "mate" => limits.mate = value().map(|v| v.clamp(1, 1000) as u32),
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
    /// Stop before `soft` when the next iteration is predicted not to fit.
    /// Off for `go movetime`: that time is given for this move only, so
    /// saving it gains nothing, while an unfinished iteration still helps.
    pub predict: bool,
}

impl TimeBudget {
    pub const UNLIMITED: TimeBudget = TimeBudget {
        soft: None,
        hard: None,
        predict: false,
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
            predict: false,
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
    let basic = (usable / moves_to_go + increment * INCREMENT_SHARE.0 / INCREMENT_SHARE.1)
        .clamp(1, max_per_move);
    let hard = (basic * HARD_LIMIT_MULTIPLIER).clamp(basic, max_per_move);
    let soft = (basic * PREDICTED_PLAN_SCALE.0 / PREDICTED_PLAN_SCALE.1).clamp(1, hard);

    TimeBudget {
        soft: Some(Duration::from_millis(soft)),
        hard: Some(Duration::from_millis(hard)),
        predict: true,
    }
}

/// Whether to start another iteration: only if it's predicted to finish
/// before `soft`. Starting one that can't finish wastes the time until `hard`.
///
/// The prediction: the next iteration takes `last_iteration × growth`, where
/// `growth` is how many times more nodes each iteration searched than the one
/// before, on average (see `iteration_growth`).
/// origin: derived — no tuned constants; the growth is measured every move.
pub fn next_iteration_fits(
    soft: Duration,
    elapsed: Duration,
    last_iteration: Duration,
    growth: f64,
) -> bool {
    let predicted = last_iteration.as_secs_f64() * growth;
    elapsed.as_secs_f64() + predicted <= soft.as_secs_f64()
}

/// Average growth in nodes per iteration from the first iteration to the
/// last: the geometric mean, `(last / first)^(1 / steps)`.
///
/// Not just `last / previous`: with a warm hash table the early iterations are
/// almost free (the table already holds their results), and then the first
/// new depth costs the full amount. A two-iteration ratio would then swing
/// from about 1x (start an iteration that can't finish) to 100x+ (stop at
/// once); the average over all iterations swings much less.
pub fn iteration_growth(first_nodes: u64, last_nodes: u64, steps: u32) -> f64 {
    let ratio = last_nodes.max(1) as f64 / first_nodes.max(1) as f64;
    ratio.powf(1.0 / steps.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_iteration_prediction() {
        let ms = Duration::from_millis;
        // Last iteration took 300 ms and iterations grow 3x, so the next should
        // take about 900 ms: 500 + 900 > 1000, don't start it.
        assert!(!next_iteration_fits(ms(1000), ms(500), ms(300), 3.0));
        // Same growth, but only 50 ms in: 50 + 900 <= 1000, start it.
        assert!(next_iteration_fits(ms(1000), ms(50), ms(300), 3.0));
    }

    #[test]
    fn growth_is_the_average_per_iteration() {
        // 100 -> 10,000 nodes over 2 steps: 10x per iteration.
        assert!((iteration_growth(100, 10_000, 2) - 10.0).abs() < 1e-9);
        // Zero nodes or zero steps don't divide by zero.
        assert!(iteration_growth(0, 0, 0).is_finite());
    }

    #[test]
    fn movetime_is_used_in_full() {
        let limits = Limits::parse(&["movetime", "1000"]);
        assert!(!plan(&limits, Color::White).predict);
        let limits = Limits::parse(&["wtime", "60000"]);
        assert!(plan(&limits, Color::White).predict);
    }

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
        let limits = Limits::parse(&["searchmoves", "e2e4", "g1f3", "e7e8q", "depth", "5"]);
        assert_eq!(limits.searchmoves, ["e2e4", "g1f3", "e7e8q"]);
        assert_eq!(limits.depth, Some(5));
        assert_eq!(Limits::parse(&["mate", "3"]).mate, Some(3));
    }

    #[test]
    fn clock_plan_is_scaled_but_stays_under_hard() {
        let limits = Limits::parse(&["wtime", "60000", "btime", "60000"]);
        let budget = plan(&limits, Color::White);
        let (soft, hard) = (budget.soft.unwrap(), budget.hard.unwrap());
        // Basic plan: (60,000 - 30) / 30 = 1,999 ms; scaled by 8/5.
        assert_eq!(soft.as_millis(), 1_999 * 8 / 5);
        assert_eq!(hard.as_millis(), 1_999 * 2);
        assert!(soft <= hard);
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
        // Planned: 60 s less overhead, over 30 moves, scaled; not half the clock.
        assert!(budget.soft.unwrap() < Duration::from_secs(4), "{budget:?}");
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
