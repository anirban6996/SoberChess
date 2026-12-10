//! `sober-chess tune`: Texel tuning. Fits the evaluation's weights to game
//! results, from positions written by `sober-chess datagen`.
//!
//! The idea: an evaluation of +300 should mean White usually wins. Turn the
//! evaluation into a predicted score with a sigmoid,
//!
//! ```text
//! predicted = 1 / (1 + e^(-eval / scale))       (0 = loss, 0.5 = draw, 1 = win)
//! ```
//!
//! and change the weights to make `(result - predicted)²` small over millions
//! of positions. The evaluation is a sum of weights (eval.rs), so each position
//! is reduced once to the list of weights it uses (its "trace") and can then
//! be re-scored for any weights with a few multiplications.
//!
//! Steps:
//! 1. `scale` is fitted first, from our own search scores: the value that
//!    best turns them into results. It ties the tuned weights to the same
//!    centipawn scale the search already uses.
//! 2. All weights start at 0 (or at the current ones with `start=current`)
//!    and are improved by gradient descent (Adam), the whole data set per step.
//! 3. The last tenth of the file (whole games) is held back and only
//!    measured, never trained on: if its error rises while the training error
//!    falls, the weights are fitting noise.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::thread;

use crate::board::Board;
use crate::eval::{
    evaluate_terms, Pair, Terms, BISHOP_PAIR, DOUBLED_PAWN, MATERIAL, MAX_PHASE, NUM_WEIGHTS,
    PASSED_PAWN, PIECE_SQUARE, ROOK_OPEN_FILE, WEIGHTS,
};
use crate::piece::Color;

// ---------------------------------------------------------------------------
// Tuning parameters (of the tuner itself)
// ---------------------------------------------------------------------------

/// Adam's step size, in centipawns per step.
/// origin: guess. Larger converges faster but jitters; check the error curve.
const LEARNING_RATE: f64 = 1.0;
/// Adam's averaging of gradients and of their squares.
/// origin: copied — the defaults from the Adam paper (Kingma & Ba, 2014).
const ADAM_BETA1: f64 = 0.9;
const ADAM_BETA2: f64 = 0.999;
/// origin: algorithm — only keeps Adam from dividing by zero.
const ADAM_EPSILON: f64 = 1e-8;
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
    /// Start from the current weights instead of zero.
    pub start_current: bool,
}

/// One position, reduced to what the tuner needs.
struct Entry {
    /// (weight index, White's count minus Black's count), nonzero only.
    features: Box<[(u16, i8)]>,
    /// Share of the middlegame value: phase / MAX_PHASE, 0.0 to 1.0.
    mg_share: f64,
    /// Game result, White's point of view: 1.0, 0.5 or 0.0.
    result: f64,
    /// Search score in centipawns, White's point of view.
    score: f64,
}

/// Counts how often each side uses each weight.
struct Trace([i16; NUM_WEIGHTS]);

impl Terms for Trace {
    fn add(&mut self, color: Color, index: usize) {
        self.0[index] += match color {
            Color::White => 1,
            Color::Black => -1,
        };
    }
}

pub fn run(settings: &Settings) -> io::Result<()> {
    let (train, validation, skipped) = load(&settings.data)?;
    eprintln!(
        "{} positions for training, {} for validation ({skipped} skipped: pawnless or unreadable)",
        train.len(),
        validation.len()
    );
    if train.is_empty() || validation.is_empty() {
        return Err(io::Error::other("not enough positions"));
    }

    let samples: Vec<(f64, f64)> = train.iter().map(|e| (e.score, e.result)).collect();
    let scale = fit_scale(&samples);
    eprintln!("scale: {scale:.1} centipawns (fitted to our search scores)");

    // Weights as floats while tuning: [mg, eg] per weight.
    let mut weights: Vec<[f64; 2]> = if settings.start_current {
        WEIGHTS
            .iter()
            .map(|&[mg, eg]| [mg as f64, eg as f64])
            .collect()
    } else {
        vec![[0.0, 0.0]; NUM_WEIGHTS]
    };
    let mut m = vec![[0.0; 2]; NUM_WEIGHTS];
    let mut v = vec![[0.0; 2]; NUM_WEIGHTS];

    let report = |epoch: usize, weights: &[[f64; 2]]| {
        let t = error(&train, weights, scale, settings.threads);
        let va = error(&validation, weights, scale, settings.threads);
        eprintln!("epoch {epoch:>5}: training error {t:.6}, validation error {va:.6}");
        va
    };
    report(0, &weights);

    for epoch in 1..=settings.epochs {
        let grad = gradient(&train, &weights, scale, settings.threads);
        // Adam: a step per weight, scaled by how consistent its gradient has been.
        let t = epoch as i32;
        for i in 0..NUM_WEIGHTS {
            for p in 0..2 {
                m[i][p] = ADAM_BETA1 * m[i][p] + (1.0 - ADAM_BETA1) * grad[i][p];
                v[i][p] = ADAM_BETA2 * v[i][p] + (1.0 - ADAM_BETA2) * grad[i][p] * grad[i][p];
                let m_hat = m[i][p] / (1.0 - ADAM_BETA1.powi(t));
                let v_hat = v[i][p] / (1.0 - ADAM_BETA2.powi(t));
                weights[i][p] -= LEARNING_RATE * m_hat / (v_hat.sqrt() + ADAM_EPSILON);
            }
        }
        if epoch % 100 == 0 || epoch == settings.epochs {
            report(epoch, &weights);
        }
    }

    normalise_piece_square(&mut weights);
    let validation_error = error(&validation, &weights, scale, settings.threads);
    let rounded: Vec<Pair> = weights
        .iter()
        .map(|&[mg, eg]| [mg.round() as i32, eg.round() as i32])
        .collect();
    let origin = format!(
        "measured — sober-chess tune on {}: {} positions, {} epochs from {}, scale {scale:.1}, validation error {validation_error:.6}",
        settings.data,
        train.len() + validation.len(),
        settings.epochs,
        if settings.start_current { "the previous weights" } else { "zero" },
    );
    fs::write(&settings.out, weights_file(&rounded, &origin))?;
    eprintln!("wrote {}", settings.out);
    Ok(())
}

/// Moves each piece-square table's average into the piece's material weight.
///
/// Every piece scores material + its square's entry, so adding x to material
/// and subtracting x from all 64 entries changes no evaluation. Tuning leaves
/// that split arbitrary (it put much of the knight's value into its table).
/// After this, material is the piece's average value and the table says how
/// much better or worse than average each square is. The average is over
/// squares the piece can stand on: pawns never stand on ranks 1 or 8, and
/// those entries are left alone. Kings: both sides always have exactly one,
/// so their material weight stays 0 and only the table is centred.
fn normalise_piece_square(weights: &mut [[f64; 2]]) {
    for piece in 0..6 {
        let table = PIECE_SQUARE + piece * 64;
        let squares: Vec<usize> = if piece == 0 {
            (8..56).collect() // ranks 7 down to 2 (rank 8 is first)
        } else {
            (0..64).collect()
        };
        for phase in 0..2 {
            let mean = squares
                .iter()
                .map(|&sq| weights[table + sq][phase])
                .sum::<f64>()
                / squares.len() as f64;
            for &sq in &squares {
                weights[table + sq][phase] -= mean;
            }
            if piece != 5 {
                weights[MATERIAL + piece][phase] += mean;
            }
        }
    }
}

/// Reads `FEN | score | result` lines. Returns (training, validation, skipped).
fn load(path: &str) -> io::Result<(Vec<Entry>, Vec<Entry>, usize)> {
    let (mut train, mut skipped) = (Vec::new(), 0);
    for line in BufReader::new(File::open(path)?).lines() {
        match parse(&line?) {
            Some(entry) => train.push(entry),
            None => skipped += 1,
        }
    }
    let validation = train.split_off(train.len() - train.len() / VALIDATION_SHARE);
    Ok((train, validation, skipped))
}

fn parse(line: &str) -> Option<Entry> {
    let mut parts = line.split(" | ");
    let board = Board::from_fen(parts.next()?).ok()?;
    let score: f64 = parts.next()?.trim().parse().ok()?;
    let result: f64 = parts.next()?.trim().parse().ok()?;

    let mut trace = Trace([0; NUM_WEIGHTS]);
    let shape = evaluate_terms(&board, &mut trace);
    // Mop-up isn't a sum of weights, so the tuner can't model pawnless endings.
    if shape.no_pawns {
        return None;
    }
    let features = trace
        .0
        .iter()
        .enumerate()
        .filter(|&(_, &count)| count != 0)
        .map(|(i, &count)| (i as u16, count as i8))
        .collect();
    Some(Entry {
        features,
        mg_share: shape.phase as f64 / MAX_PHASE as f64,
        result,
        score,
    })
}

/// The evaluation in centipawns, White's point of view, as a float.
fn eval(entry: &Entry, weights: &[[f64; 2]]) -> f64 {
    let (mut mg, mut eg) = (0.0, 0.0);
    for &(i, count) in &entry.features {
        let [w_mg, w_eg] = weights[i as usize];
        mg += w_mg * count as f64;
        eg += w_eg * count as f64;
    }
    mg * entry.mg_share + eg * (1.0 - entry.mg_share)
}

fn sigmoid(eval: f64, scale: f64) -> f64 {
    1.0 / (1.0 + (-eval / scale).exp())
}

/// Splits `entries` into one chunk per thread and adds up `f` over all of
/// them. Scoped threads may borrow `entries`: the scope ends, and all threads
/// with it, before the borrow does, so no `Arc` is needed.
fn parallel_sum<T: Send>(
    entries: &[Entry],
    threads: usize,
    zero: impl Fn() -> T + Sync,
    f: impl Fn(&mut T, &Entry) + Sync,
    combine: impl Fn(&mut T, T),
) -> T {
    let chunk = entries.len().div_ceil(threads.max(1)).max(1);
    let parts: Vec<T> = thread::scope(|scope| {
        let handles: Vec<_> = entries
            .chunks(chunk)
            .map(|part| {
                let (zero, f) = (&zero, &f);
                scope.spawn(move || {
                    let mut total = zero();
                    for entry in part {
                        f(&mut total, entry);
                    }
                    total
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("tuner thread panicked"))
            .collect()
    });
    let mut total = zero();
    for part in parts {
        combine(&mut total, part);
    }
    total
}

/// Mean squared error between results and predictions.
fn error(entries: &[Entry], weights: &[[f64; 2]], scale: f64, threads: usize) -> f64 {
    let sum = parallel_sum(
        entries,
        threads,
        || 0.0,
        |total, e| *total += (e.result - sigmoid(eval(e, weights), scale)).powi(2),
        |total, part| *total += part,
    );
    sum / entries.len() as f64
}

/// Gradient of the mean squared error with respect to every weight.
///
/// For one position, with p = sigmoid(eval / scale):
///   d(error)/d(eval) = 2 (p - result) · p (1 - p) / scale
/// and eval uses weight i's middlegame part `count · mg_share` times and its
/// endgame part `count · (1 - mg_share)` times.
fn gradient(entries: &[Entry], weights: &[[f64; 2]], scale: f64, threads: usize) -> Vec<[f64; 2]> {
    let mut grad = parallel_sum(
        entries,
        threads,
        || vec![[0.0; 2]; NUM_WEIGHTS],
        |total, e| {
            let p = sigmoid(eval(e, weights), scale);
            let d = 2.0 * (p - e.result) * p * (1.0 - p) / scale;
            for &(i, count) in &e.features {
                let g = d * count as f64;
                total[i as usize][0] += g * e.mg_share;
                total[i as usize][1] += g * (1.0 - e.mg_share);
            }
        },
        |total, part| {
            for (t, p) in total.iter_mut().zip(part) {
                t[0] += p[0];
                t[1] += p[1];
            }
        },
    );
    let n = entries.len() as f64;
    for g in &mut grad {
        g[0] /= n;
        g[1] /= n;
    }
    grad
}

/// The scale that best turns our search scores into results: a golden-section
/// search on the error, which has one minimum in `scale`.
/// origin: derived — the bounds only need to bracket any sensible scale
/// (1 to 10,000 centipawns); the answer comes from the data.
/// `samples` are (search score, result) pairs, both from White's side.
pub fn fit_scale(samples: &[(f64, f64)]) -> f64 {
    let err = |scale: f64| {
        samples
            .iter()
            .map(|&(score, result)| (result - sigmoid(score, scale)).powi(2))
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
    let pairs = |range: std::ops::Range<usize>| {
        w[range]
            .iter()
            .map(|[mg, eg]| format!("[{mg}, {eg}]"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut s = String::new();
    s += "// The evaluation's weights: one [middlegame, endgame] pair each, in the\n";
    s += "// layout given by the index constants in eval.rs. Written by\n";
    s += "// `sober-chess tune`, and fine to edit by hand. Included into eval.rs.\n";
    s += "//\n";
    s += &format!("// origin: {origin}\n\n");
    s += "#[rustfmt::skip]\n";
    s += "pub const WEIGHTS: [Pair; NUM_WEIGHTS] = [\n";
    s += "    // Material: pawn, knight, bishop, rook, queen, king.\n";
    s += &format!("    {},\n", pairs(MATERIAL..MATERIAL + 6));
    for (piece, name) in ["pawn", "knight", "bishop", "rook", "queen", "king"]
        .iter()
        .enumerate()
    {
        s += &format!("    // Piece-square: {name}, White's view, rank 8 first.\n");
        for rank in 0..8 {
            let row = PIECE_SQUARE + piece * 64 + rank * 8;
            let cells: Vec<String> = w[row..row + 8]
                .iter()
                .map(|[mg, eg]| format!("[{mg:4}, {eg:4}]"))
                .collect();
            s += &format!("    {},\n", cells.join(", "));
        }
    }
    s += "    // Bishop pair.\n";
    s += &format!("    {},\n", pairs(BISHOP_PAIR..BISHOP_PAIR + 1));
    s += "    // Passed pawn by relative rank (index 1 = 2nd rank).\n";
    s += &format!("    {},\n", pairs(PASSED_PAWN..PASSED_PAWN + 8));
    s += "    // Doubled pawn, isolated pawn.\n";
    s += &format!("    {},\n", pairs(DOUBLED_PAWN..DOUBLED_PAWN + 2));
    s += "    // Rook on open file, rook on semi-open file.\n";
    s += &format!("    {},\n", pairs(ROOK_OPEN_FILE..ROOK_OPEN_FILE + 2));
    s += "];\n";
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::evaluate;

    #[test]
    fn trace_reproduces_the_evaluation() {
        // With the engine's own weights, eval() over the trace must match
        // evaluate() (up to the engine's integer rounding).
        let weights: Vec<[f64; 2]> = WEIGHTS
            .iter()
            .map(|&[mg, eg]| [mg as f64, eg as f64])
            .collect();
        for fen in [
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        ] {
            let entry = parse(&format!("{fen} | 0 | 0.5")).unwrap();
            let board = Board::from_fen(fen).unwrap();
            let engine = match board.side {
                Color::White => evaluate(&board),
                Color::Black => -evaluate(&board),
            };
            assert!(
                (eval(&entry, &weights) - engine as f64).abs() <= 1.0,
                "{fen}"
            );
        }
    }

    #[test]
    fn gradient_matches_a_numerical_estimate() {
        let entries: Vec<Entry> = [
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | 0 | 1.0",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1 | 0 | 0.0",
        ]
        .iter()
        .map(|l| parse(l).unwrap())
        .collect();
        let mut weights = vec![[10.0, 20.0]; NUM_WEIGHTS];
        let grad = gradient(&entries, &weights, 200.0, 1);
        // Nudge the pawn's material weight (both positions have pawns).
        for phase in 0..2 {
            let h = 1e-3;
            weights[MATERIAL][phase] += h;
            let up = error(&entries, &weights, 200.0, 1);
            weights[MATERIAL][phase] -= 2.0 * h;
            let down = error(&entries, &weights, 200.0, 1);
            weights[MATERIAL][phase] += h;
            let numerical = (up - down) / (2.0 * h);
            assert!((numerical - grad[MATERIAL][phase]).abs() < 1e-9);
        }
    }

    #[test]
    fn normalising_changes_no_evaluation() {
        let entry =
            parse("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | 0 | 0.5")
                .unwrap();
        // Arbitrary but different weights everywhere.
        let mut weights: Vec<[f64; 2]> = (0..NUM_WEIGHTS)
            .map(|i| [(i % 37) as f64 * 3.0, (i % 23) as f64 * 5.0])
            .collect();
        let before = eval(&entry, &weights);
        normalise_piece_square(&mut weights);
        assert!((eval(&entry, &weights) - before).abs() < 1e-9);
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
