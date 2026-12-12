//! `sober-chess tune`: Texel tuning. Fits the evaluation's weights to our own
//! games, from positions written by `sober-chess datagen`.
//!
//! The idea: an evaluation of +300 should mean White usually wins. Turn the
//! evaluation into a predicted score with a sigmoid,
//!
//! ```text
//! predicted = 1 / (1 + e^(-eval / scale))       (0 = loss, 0.5 = draw, 1 = win)
//! ```
//!
//! and change the weights to make `(target - predicted)^2` small over millions
//! of positions. The evaluation is a sum of weights (eval.rs), so each position
//! is reduced once to the list of weights it uses (its "trace") and can then
//! be re-scored for any weights with a few multiplications.
//!
//! The target mixes two things we know about a position: how the game ended
//! (true, but one move later can decide it), and what a deeper search thought
//! of it (less noisy, but only as good as that engine).
//!
//! Steps:
//! 1. `scale` is fitted first, from our own search scores: the value that
//!    best turns them into results. It ties the tuned weights to the same
//!    centipawn scale the search already uses.
//! 2. All weights start at 0 and are improved by gradient descent (Adam), a
//!    batch of positions per step, with smaller and smaller steps.
//! 3. The last tenth of the file (whole games) is held back and only
//!    measured, never trained on: if its error rises while the training error
//!    falls, the weights are fitting noise.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::thread;

use crate::board::Board;
use crate::eval::{
    evaluate_terms, Pair, Terms, LAYOUT, MATERIAL, MAX_PHASE, MOBILITY_BISHOP, MOBILITY_KNIGHT,
    MOBILITY_QUEEN, MOBILITY_ROOK, NUM_WEIGHTS, PIECE_SQUARE,
};
use crate::piece::{Color, PieceType};

// ---------------------------------------------------------------------------
// Tuning parameters (of the tuner itself)
// ---------------------------------------------------------------------------

/// Adam's first step size, in centipawns. It shrinks evenly to zero, so the
/// weights settle instead of jittering around the best values.
/// origin: guess. Larger converges faster but jitters; check the error curve.
const LEARNING_RATE: f64 = 2.0;
/// Positions per step.
/// origin: guess — big enough for a steady gradient, small enough that one
/// pass over millions of positions makes hundreds of steps.
const BATCH: usize = 16_384;
/// Adam's averaging of gradients and of their squares.
/// origin: copied — the defaults from the Adam paper (Kingma & Ba, 2014).
const ADAM_BETA1: f64 = 0.9;
const ADAM_BETA2: f64 = 0.999;
/// origin: algorithm — only keeps Adam from dividing by zero.
const ADAM_EPSILON: f64 = 1e-12;
/// Pulls every weight gently toward 0, so one that hardly any position uses
/// stays small instead of fitting a handful of games. At this share of the
/// positions, the pull is as strong as the data.
/// origin: guess.
const PULL_SHARE: f64 = 1e-6;
/// The last this-many-th of the file is held back for validation. The end of
/// the file, not every n-th line: datagen writes each game as one block, and
/// positions from one game share its result, so they must all go to the same
/// side.
/// origin: guess.
const VALIDATION_SHARE: usize = 10;

pub struct Settings {
    pub data: String,
    pub out: String,
    pub epochs: usize,
    pub threads: usize,
    /// Use only every n-th position: they all have to fit in memory, and
    /// neighbours in a game are nearly the same position anyway.
    pub every: usize,
    /// The game result's share of the target; the search score gets the rest.
    pub result_weight: f64,
}

/// Positions, reduced to what the tuner needs. All their features share one
/// list: one allocation instead of millions.
#[derive(Default)]
struct Positions {
    /// (weight index, White's count minus Black's count), nonzero only.
    features: Vec<(u16, i8)>,
    entries: Vec<Entry>,
}

struct Entry {
    /// Where this position's features end; they start where the last one's end.
    end: usize,
    /// Share of the middlegame value: phase / MAX_PHASE, 0.0 to 1.0.
    mg_share: f32,
    /// Game result, White's point of view: 1.0, 0.5 or 0.0.
    result: f32,
    /// Search score in centipawns, White's point of view.
    score: f32,
}

impl Positions {
    fn features_of(&self, i: usize) -> &[(u16, i8)] {
        let start = if i == 0 { 0 } else { self.entries[i - 1].end };
        &self.features[start..self.entries[i].end]
    }

    /// The evaluation in centipawns, White's point of view, as a float.
    fn eval(&self, i: usize, weights: &[[f64; 2]]) -> f64 {
        let (mut mg, mut eg) = (0.0, 0.0);
        for &(w, count) in self.features_of(i) {
            let [w_mg, w_eg] = weights[w as usize];
            mg += w_mg * count as f64;
            eg += w_eg * count as f64;
        }
        let share = self.entries[i].mg_share as f64;
        mg * share + eg * (1.0 - share)
    }

    /// Adds a `FEN | score | result` line. False if it can't be used.
    fn push(&mut self, line: &str) -> bool {
        let Some((board, score, result)) = parse(line) else {
            return false;
        };
        let mut trace = Trace([0; NUM_WEIGHTS]);
        let shape = evaluate_terms(&board, &mut trace);
        // Mop-up isn't a sum of weights, so the tuner can't model pawnless endings.
        if shape.no_pawns {
            return false;
        }
        let used = trace.0.iter().enumerate().filter(|&(_, &count)| count != 0);
        self.features
            .extend(used.map(|(i, &count)| (i as u16, count as i8)));
        self.entries.push(Entry {
            end: self.features.len(),
            mg_share: shape.phase as f32 / MAX_PHASE as f32,
            result,
            score,
        });
        true
    }
}

/// Counts how often each side uses each weight.
struct Trace([i16; NUM_WEIGHTS]);

impl Terms for Trace {
    fn add(&mut self, color: Color, index: usize, count: u32) {
        self.0[index] += match color {
            Color::White => count as i16,
            Color::Black => -(count as i16),
        };
    }
}

/// What to fit: the target for each position, and how to compare with it.
struct Goal {
    scale: f64,
    result_weight: f64,
}

impl Goal {
    fn target(&self, entry: &Entry) -> f64 {
        let searched = sigmoid(entry.score as f64, self.scale);
        self.result_weight * entry.result as f64 + (1.0 - self.result_weight) * searched
    }
}

pub fn run(settings: &Settings) -> io::Result<()> {
    let (train, validation, skipped) = load(&settings.data, settings.every)?;
    let (count, held_back) = (train.entries.len(), validation.entries.len());
    eprintln!(
        "{count} positions for training, {held_back} for validation ({skipped} skipped: pawnless or unreadable)"
    );
    if count == 0 || held_back == 0 {
        return Err(io::Error::other("not enough positions"));
    }
    let goal = Goal {
        scale: fit_scale(&train.entries),
        result_weight: settings.result_weight,
    };
    let scale = goal.scale;
    eprintln!("scale: {scale:.1} centipawns (fitted to our search scores)");

    // Weights as floats while tuning: [mg, eg] per weight.
    let mut weights = vec![[0.0; 2]; NUM_WEIGHTS];
    let mut m = vec![[0.0; 2]; NUM_WEIGHTS];
    let mut v = vec![[0.0; 2]; NUM_WEIGHTS];
    // How fast the error's slope changes with a weight that every position
    // uses, at an even position: 2 (p (1 - p) / scale)^2 with p = 1/2.
    let pull = PULL_SHARE * 2.0 * (0.25 / scale).powi(2);

    let batches = count.div_ceil(BATCH);
    let steps = settings.epochs * batches;
    let mut step = 0;
    for epoch in 1..=settings.epochs {
        for batch in 0..batches {
            let grad = gradient(&train, batch, batches, &weights, &goal, settings.threads);
            let rate = LEARNING_RATE * (1.0 - step as f64 / steps as f64);
            step += 1;
            let t = step;
            // Adam: a step per weight, scaled by how consistent its gradient
            // has been.
            for i in 0..NUM_WEIGHTS {
                for p in 0..2 {
                    let g = grad[i][p] + pull * weights[i][p];
                    m[i][p] = ADAM_BETA1 * m[i][p] + (1.0 - ADAM_BETA1) * g;
                    v[i][p] = ADAM_BETA2 * v[i][p] + (1.0 - ADAM_BETA2) * g * g;
                    let m_hat = m[i][p] / (1.0 - ADAM_BETA1.powi(t));
                    let v_hat: f64 = v[i][p] / (1.0 - ADAM_BETA2.powi(t));
                    weights[i][p] -= rate * m_hat / (v_hat.sqrt() + ADAM_EPSILON);
                }
            }
        }
        let t = error(&train, &weights, &goal, settings.threads);
        let va = error(&validation, &weights, &goal, settings.threads);
        eprintln!("epoch {epoch:>3}: training error {t:.6}, validation error {va:.6}");
    }

    normalise(&mut weights);
    let result_only = Goal {
        scale,
        result_weight: 1.0,
    };
    let against_results = error(&validation, &weights, &result_only, settings.threads);
    eprintln!("validation error against game results alone: {against_results:.6}");
    let rounded: Vec<Pair> = weights
        .iter()
        .map(|&[mg, eg]| [mg.round() as i32, eg.round() as i32])
        .collect();
    let name = settings.data.rsplit('/').next().unwrap_or(&settings.data);
    let origin = format!(
        "measured — sober-chess tune on {name}: {} positions, {} epochs from zero,\n// result weight {}, scale {scale:.1}, validation error {against_results:.6} against game results",
        count + held_back,
        settings.epochs,
        settings.result_weight,
    );
    fs::write(&settings.out, weights_file(&rounded, &origin))?;
    eprintln!("wrote {}", settings.out);
    Ok(())
}

/// Moves the average of each piece-square and mobility table into the piece's
/// material weight.
///
/// Every piece scores material + one entry of each of its tables, so adding x
/// to material and subtracting x from a whole table changes no evaluation.
/// Tuning leaves that split arbitrary. After this, material is the piece's
/// average value and a table says how much better or worse than average each
/// entry is. Pawns never stand on ranks 1 or 8, so those entries are left
/// alone. Kings: both sides always have exactly one, so their material weight
/// stays 0 and only the table is centred.
fn normalise(weights: &mut [[f64; 2]]) {
    let pawn = PieceType::Pawn.index();
    let king = PieceType::King.index();
    let mut centre = |table: std::ops::Range<usize>, kind: usize| {
        for phase in 0..2 {
            let sum: f64 = weights[table.clone()].iter().map(|w| w[phase]).sum();
            let mean = sum / table.len() as f64;
            for w in &mut weights[table.clone()] {
                w[phase] -= mean;
            }
            if kind != king {
                weights[MATERIAL + kind][phase] += mean;
            }
        }
    };
    for kind in 0..6 {
        let start = PIECE_SQUARE + kind * 64;
        // Ranks 7 down to 2 for pawns (rank 8 is first).
        let used = if kind == pawn { 8..56 } else { 0..64 };
        centre(start + used.start..start + used.end, kind);
    }
    for (kind, start) in [
        (PieceType::Knight, MOBILITY_KNIGHT),
        (PieceType::Bishop, MOBILITY_BISHOP),
        (PieceType::Rook, MOBILITY_ROOK),
        (PieceType::Queen, MOBILITY_QUEEN),
    ] {
        let size = LAYOUT.iter().find(|group| group.1 == start);
        centre(start..start + size.map_or(0, |group| group.2), kind.index());
    }
}

/// Reads every `every`-th line. Returns (training, validation, skipped).
fn load(path: &str, every: usize) -> io::Result<(Positions, Positions, usize)> {
    // Lines have about the same length, so the file size says where its last
    // tenth starts.
    let size = fs::metadata(path)?.len();
    let training_bytes = size - size / VALIDATION_SHARE as u64;
    let (mut train, mut validation) = (Positions::default(), Positions::default());
    let (mut skipped, mut read) = (0, 0);
    // The game being read when the validation part starts stays in training:
    // a new game starts when the full-move number drops.
    let (mut validating, mut last_move) = (false, 0);
    for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let line = line?;
        read += line.len() as u64 + 1;
        if !validating && read > training_bytes {
            let number = full_move_number(&line);
            validating = last_move != 0 && number < last_move;
            last_move = number;
        }
        if i % every != 0 {
            continue;
        }
        let set = if validating {
            &mut validation
        } else {
            &mut train
        };
        if !set.push(&line) {
            skipped += 1;
        }
    }
    Ok((train, validation, skipped))
}

fn full_move_number(line: &str) -> u32 {
    let fen = line.split(" | ").next().unwrap_or("");
    let last = fen.split(' ').next_back().unwrap_or("");
    last.parse().unwrap_or(0)
}

/// `FEN | score | result`.
fn parse(line: &str) -> Option<(Board, f32, f32)> {
    let mut parts = line.split(" | ");
    let board = Board::from_fen(parts.next()?).ok()?;
    let score = parts.next()?.trim().parse().ok()?;
    let result = parts.next()?.trim().parse().ok()?;
    Some((board, score, result))
}

fn sigmoid(eval: f64, scale: f64) -> f64 {
    1.0 / (1.0 + (-eval / scale).exp())
}

/// Runs `f` on every index in `0..count`, split between threads, and returns
/// each thread's total. Scoped threads may borrow the data: the scope ends,
/// and all threads with it, before the borrow does, so no `Arc` is needed.
fn parallel<T: Send>(
    count: usize,
    threads: usize,
    zero: impl Fn() -> T + Sync,
    f: impl Fn(&mut T, usize) + Sync,
) -> Vec<T> {
    let chunk = count.div_ceil(threads).max(1);
    thread::scope(|scope| {
        let handles: Vec<_> = (0..count)
            .step_by(chunk)
            .map(|start| {
                let (zero, f) = (&zero, &f);
                scope.spawn(move || {
                    let mut total = zero();
                    for i in start..(start + chunk).min(count) {
                        f(&mut total, i);
                    }
                    total
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("tuner thread panicked"))
            .collect()
    })
}

/// Mean squared error between targets and predictions.
fn error(positions: &Positions, weights: &[[f64; 2]], goal: &Goal, threads: usize) -> f64 {
    let count = positions.entries.len();
    let sums = parallel(
        count,
        threads,
        || 0.0,
        |total, i| {
            let p = sigmoid(positions.eval(i, weights), goal.scale);
            *total += (goal.target(&positions.entries[i]) - p).powi(2);
        },
    );
    sums.iter().sum::<f64>() / count as f64
}

/// Gradient of the mean squared error with respect to every weight, over
/// batch number `batch` of `batches`: every `batches`-th position, so a batch
/// is spread over many games.
///
/// For one position, with p = sigmoid(eval / scale):
///   d(error)/d(eval) = 2 (p - target) p (1 - p) / scale
/// and eval uses weight i's middlegame part `count * mg_share` times and its
/// endgame part `count * (1 - mg_share)` times.
fn gradient(
    positions: &Positions,
    batch: usize,
    batches: usize,
    weights: &[[f64; 2]],
    goal: &Goal,
    threads: usize,
) -> Vec<[f64; 2]> {
    let count = (positions.entries.len() - batch).div_ceil(batches);
    let parts = parallel(
        count,
        threads,
        || vec![[0.0; 2]; NUM_WEIGHTS],
        |total, n| {
            let i = batch + n * batches;
            let entry = &positions.entries[i];
            let p = sigmoid(positions.eval(i, weights), goal.scale);
            let d = 2.0 * (p - goal.target(entry)) * p * (1.0 - p) / goal.scale;
            let share = entry.mg_share as f64;
            for &(w, count) in positions.features_of(i) {
                let g = d * count as f64;
                total[w as usize][0] += g * share;
                total[w as usize][1] += g * (1.0 - share);
            }
        },
    );
    let mut grad = vec![[0.0; 2]; NUM_WEIGHTS];
    for part in parts {
        for (total, g) in grad.iter_mut().zip(part) {
            total[0] += g[0] / count as f64;
            total[1] += g[1] / count as f64;
        }
    }
    grad
}

/// The scale that best turns our search scores into results: a golden-section
/// search on the error, which has one minimum in `scale`.
/// origin: derived — the bounds only need to bracket any sensible scale
/// (1 to 10,000 centipawns); the answer comes from the data.
fn fit_scale(entries: &[Entry]) -> f64 {
    let err = |scale: f64| {
        entries
            .iter()
            .map(|e| (e.result as f64 - sigmoid(e.score as f64, scale)).powi(2))
            .sum::<f64>()
    };
    // Searched on log(scale), since it could be anywhere from 1 to 10,000.
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (0f64, 10_000f64.ln());
    while hi - lo > 1e-4 {
        let a = hi - ratio * (hi - lo);
        let b = lo + ratio * (hi - lo);
        if err(a.exp()) < err(b.exp()) {
            hi = b;
        } else {
            lo = a;
        }
    }
    ((lo + hi) / 2.0).exp()
}

/// Writes weights in the same layout as src/weights.rs.
fn weights_file(w: &[Pair], origin: &str) -> String {
    let mut s = String::new();
    s += "// The evaluation's weights: one [middlegame, endgame] pair each, in the\n";
    s += "// order of `layout!` in eval.rs, which explains each group. Written by\n";
    s += "// `sober-chess tune`. Included into eval.rs.\n";
    s += "//\n";
    s += &format!("// origin: {origin}\n\n");
    s += "#[rustfmt::skip]\n";
    s += "pub const WEIGHTS: [Pair; NUM_WEIGHTS] = [\n";
    for &(name, start, len) in LAYOUT {
        // Squares and ranks come in eights, victims in fives.
        let per_row = if name == "THREAT" { 5 } else { 8 };
        s += &format!("    // {name}\n");
        for (row, cells) in w[start..start + len].chunks(per_row).enumerate() {
            if name == "PIECE_SQUARE" && row % 8 == 0 {
                let pieces = ["pawn", "knight", "bishop", "rook", "queen", "king"];
                s += &format!("    // {}, White's view, rank 8 first\n", pieces[row / 8]);
            }
            let cells: Vec<String> = cells
                .iter()
                .map(|[mg, eg]| format!("[{mg:4}, {eg:4}]"))
                .collect();
            s += &format!("    {},\n", cells.join(", "));
        }
    }
    s += "];\n";
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{evaluate, TEMPO, WEIGHTS};

    const FENS: [&str; 4] = [
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "6k1/5ppp/8/3P4/8/2n2N2/5PPP/3R2K1 b - - 0 1",
    ];

    fn positions(result: &str) -> Positions {
        let mut positions = Positions::default();
        for fen in FENS {
            assert!(positions.push(&format!("{fen} | 35 | {result}")));
        }
        positions
    }

    /// Arbitrary but different weights everywhere.
    fn mixed_weights() -> Vec<[f64; 2]> {
        (0..NUM_WEIGHTS)
            .map(|i| [(i % 37) as f64 * 3.0, (i % 23) as f64 * 5.0])
            .collect()
    }

    #[test]
    fn trace_reproduces_the_evaluation() {
        // With the engine's own weights, eval() over the trace must match
        // evaluate() (up to the engine's integer rounding).
        let weights: Vec<[f64; 2]> = WEIGHTS
            .iter()
            .map(|&[mg, eg]| [mg as f64, eg as f64])
            .collect();
        let positions = positions("0.5");
        for (i, fen) in FENS.iter().enumerate() {
            let board = Board::from_fen(fen).unwrap();
            let engine = match board.side {
                Color::White => evaluate(&board),
                Color::Black => -evaluate(&board),
            };
            let traced = positions.eval(i, &weights);
            assert!((traced - engine as f64).abs() <= 1.0, "{fen}");
        }
    }

    #[test]
    fn gradient_matches_a_numerical_estimate() {
        let positions = positions("1.0");
        let goal = Goal {
            scale: 200.0,
            result_weight: 0.5,
        };
        let mut weights = vec![[1.0, 2.0]; NUM_WEIGHTS];
        let grad = gradient(&positions, 0, 1, &weights, &goal, 2);
        // Nudge the pawn's material weight and the side-to-move bonus.
        for w in [MATERIAL, TEMPO] {
            for phase in 0..2 {
                let h = 1e-3;
                weights[w][phase] += h;
                let up = error(&positions, &weights, &goal, 1);
                weights[w][phase] -= 2.0 * h;
                let down = error(&positions, &weights, &goal, 1);
                weights[w][phase] += h;
                let numerical = (up - down) / (2.0 * h);
                assert!((numerical - grad[w][phase]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn normalising_changes_no_evaluation() {
        let positions = positions("0.5");
        let before = mixed_weights();
        let mut after = before.clone();
        normalise(&mut after);
        for i in 0..FENS.len() {
            assert!((positions.eval(i, &before) - positions.eval(i, &after)).abs() < 1e-9);
        }
    }

    #[test]
    fn written_file_has_every_weight() {
        let text = weights_file(&WEIGHTS, "test");
        // Weight pairs are the bracketed lists of two numbers.
        let pairs = text
            .split('[')
            .filter(|cell| {
                let inside = cell.split(']').next().unwrap_or("");
                let numbers: Vec<_> = inside.split(',').map(str::trim).collect();
                numbers.len() == 2 && numbers.iter().all(|n| n.parse::<i32>().is_ok())
            })
            .count();
        assert_eq!(pairs, NUM_WEIGHTS);
    }
}
