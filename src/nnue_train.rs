//! `sober-chess nnue-train`: trains the NNUE (nnue.rs) from random weights on
//! positions written by `sober-chess datagen`. No outside data or networks.
//!
//! Like Texel tuning (tune.rs), it predicts results through a sigmoid and
//! makes the squared error small; the difference is the hidden layer.
//! 1. `scale` is fitted to our search scores, as in tune.rs. The network's
//!    output is in units of `scale` centipawns: sigmoid(output) is the
//!    predicted score.
//! 2. Each position's target mixes how the game ended with what the search
//!    thought: `RESULT_WEIGHT · result + (1 - RESULT_WEIGHT) · sigmoid(score / scale)`.
//! 3. Float weights start random and are trained by Adam on mini-batches,
//!    shuffled every epoch. The last tenth of the file (whole games) is only
//!    measured, never trained on.
//! 4. The float network is converted to integers (`quantise`) and written in
//!    nnue.rs's format, with a text file of how it was made next to it.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::thread;

use crate::board::Board;
use crate::nnue::{active_inputs, Network, INPUTS};
use crate::piece::Color;
use crate::tune::fit_scale;
use crate::zobrist::split_mix;

// ---------------------------------------------------------------------------
// Training parameters
// ---------------------------------------------------------------------------

/// Adam's step size.
/// origin: copied — the default from the Adam paper (Kingma & Ba, 2014).
const DEFAULT_LEARNING_RATE: f32 = 0.001;
/// origin: copied — Adam paper defaults.
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
/// origin: algorithm — only keeps Adam from dividing by zero.
const ADAM_EPSILON: f32 = 1e-8;
/// How much of the target is the game's result rather than the search score.
/// origin: guess. To be tuned by SPRT.
const DEFAULT_RESULT_WEIGHT: f32 = 0.5;
/// origin: guess. Changes the noise in each step, not the answer.
const DEFAULT_BATCH: usize = 16_384;
/// origin: guess. To be tuned by SPRT (bigger is smarter but slower).
const DEFAULT_HIDDEN: usize = 128;
/// The last this-many-th of the file is held back (see tune.rs).
/// origin: guess.
const VALIDATION_SHARE: usize = 10;
/// Starting weights. About 30 inputs are on per position, and the sum of 30
/// uniform(-a, a) values has standard deviation a·√10. Picking a = 0.15 makes
/// that about 0.5: hidden values start spread over the clipped ReLU's [0, 1]
/// range instead of stuck at its ends, where they wouldn't learn.
/// origin: derived — from the input count; the 0.5 target is a guess.
const INIT_FIRST_LAYER: f32 = 0.15;
/// Hidden biases start in the middle of [0, 1], for the same reason.
/// origin: guess.
const INIT_HIDDEN_BIAS: f32 = 0.5;

pub struct Settings {
    pub data: String,
    pub out: String,
    pub hidden: usize,
    pub epochs: usize,
    pub batch: usize,
    pub learning_rate: f32,
    pub result_weight: f32,
    pub threads: usize,
    pub seed: u64,
}

impl Settings {
    pub fn new(data: String) -> Settings {
        Settings {
            data,
            out: "data/nnue.bin".into(),
            hidden: DEFAULT_HIDDEN,
            epochs: 10,
            batch: DEFAULT_BATCH,
            learning_rate: DEFAULT_LEARNING_RATE,
            result_weight: DEFAULT_RESULT_WEIGHT,
            threads: 1,
            seed: 1,
        }
    }
}

/// One training position: the inputs that are on from each side's view, the
/// side to move first, and the target score for the side to move.
struct Entry {
    ours: Box<[u16]>,
    theirs: Box<[u16]>,
    target: f32,
}

/// The float network being trained. All parameters in one vector, so Adam
/// treats them alike: `w1` (INPUTS × hidden), `b1`, `w2` (2 × hidden), `b2`.
struct Model {
    hidden: usize,
    params: Vec<f32>,
}

impl Model {
    fn len(hidden: usize) -> usize {
        INPUTS * hidden + hidden + 2 * hidden + 1
    }
    fn b1_at(&self) -> usize {
        INPUTS * self.hidden
    }
    fn w2_at(&self) -> usize {
        self.b1_at() + self.hidden
    }
    fn b2_at(&self) -> usize {
        self.w2_at() + 2 * self.hidden
    }

    fn random(hidden: usize, seed: u64) -> Model {
        let mut state = seed;
        let mut uniform = |a: f32| {
            let value;
            (state, value) = split_mix(state);
            ((value >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0) * a
        };
        let mut params = vec![0.0; Model::len(hidden)];
        let model = Model {
            hidden,
            params: Vec::new(),
        };
        // Output weights start small, so the first outputs are near 0 (a draw).
        // origin: guess — 1/√(inputs to the output).
        let init_output = 1.0 / ((2 * hidden) as f32).sqrt();
        for (i, p) in params.iter_mut().enumerate() {
            *p = if i < model.b1_at() {
                uniform(INIT_FIRST_LAYER)
            } else if i < model.w2_at() {
                INIT_HIDDEN_BIAS
            } else if i < model.b2_at() {
                uniform(init_output)
            } else {
                0.0
            };
        }
        Model { hidden, params }
    }

    /// The output (in `scale` units) and both hidden layers before clipping.
    fn forward(&self, e: &Entry, ours: &mut [f32], theirs: &mut [f32]) -> f32 {
        let h = self.hidden;
        let p = &self.params;
        for (acc, inputs) in [(&mut *ours, &e.ours), (&mut *theirs, &e.theirs)] {
            acc.copy_from_slice(&p[self.b1_at()..self.w2_at()]);
            for &i in inputs.iter() {
                let column = &p[i as usize * h..(i as usize + 1) * h];
                for (a, w) in acc.iter_mut().zip(column) {
                    *a += w;
                }
            }
        }
        let w2 = &p[self.w2_at()..self.b2_at()];
        let mut out = p[self.b2_at()];
        for (values, weights) in [(&*ours, &w2[..h]), (&*theirs, &w2[h..])] {
            out += values
                .iter()
                .zip(weights)
                .map(|(&v, &w)| v.clamp(0.0, 1.0) * w)
                .sum::<f32>();
        }
        out
    }

    /// Adds this position's error gradient to `grad`, and returns its error.
    fn backward(&self, e: &Entry, grad: &mut [f32], ours: &mut [f32], theirs: &mut [f32]) -> f32 {
        let out = self.forward(e, ours, theirs);
        let predicted = sigmoid(out);
        // d(error)/d(out) for error = (predicted - target)².
        let d = 2.0 * (predicted - e.target) * predicted * (1.0 - predicted);
        let h = self.hidden;
        let (w2_at, b1_at, b2_at) = (self.w2_at(), self.b1_at(), self.b2_at());
        grad[b2_at] += d;
        for (half, values, inputs) in [(0, &*ours, &e.ours), (1, &*theirs, &e.theirs)] {
            for j in 0..h {
                let v = values[j];
                grad[w2_at + half * h + j] += d * v.clamp(0.0, 1.0);
                // The clipped ReLU passes gradient only inside (0, 1).
                if v > 0.0 && v < 1.0 {
                    let dv = d * self.params[w2_at + half * h + j];
                    grad[b1_at + j] += dv;
                    for &i in inputs.iter() {
                        grad[i as usize * h + j] += dv;
                    }
                }
            }
        }
        (predicted - e.target).powi(2)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn run(settings: &Settings) -> io::Result<()> {
    let (raw_train, raw_validation, skipped) = load(&settings.data)?;
    eprintln!(
        "{} training positions, {} for validation, {skipped} lines skipped",
        raw_train.len(),
        raw_validation.len()
    );
    let samples: Vec<(f64, f64)> = raw_train.iter().map(|r| (r.score, r.result)).collect();
    let scale = fit_scale(&samples) as f32;
    eprintln!("scale {scale:.1} (fitted to our search scores)");
    let to_entries = |raw: Vec<Raw>| -> Vec<Entry> {
        raw.into_iter()
            .map(|r| r.entry(scale, settings.result_weight))
            .collect()
    };
    let (mut train, validation) = (to_entries(raw_train), to_entries(raw_validation));

    let mut model = Model::random(settings.hidden, settings.seed);
    let mut adam_m = vec![0.0f32; model.params.len()];
    let mut adam_v = vec![0.0f32; model.params.len()];
    let mut step = 0i32;
    let mut log = String::new();
    let mut rng = settings.seed ^ 0x5EED;

    for epoch in 1..=settings.epochs {
        shuffle(&mut train, &mut rng);
        let mut train_error = 0.0;
        for batch in train.chunks(settings.batch) {
            let (grad, err) = batch_gradient(&model, batch, settings.threads);
            train_error += err;
            step += 1;
            let lr = settings.learning_rate * (1.0 - ADAM_BETA2.powi(step)).sqrt()
                / (1.0 - ADAM_BETA1.powi(step));
            for (i, g) in grad.into_iter().enumerate() {
                let g = g / batch.len() as f32;
                adam_m[i] = ADAM_BETA1 * adam_m[i] + (1.0 - ADAM_BETA1) * g;
                adam_v[i] = ADAM_BETA2 * adam_v[i] + (1.0 - ADAM_BETA2) * g * g;
                model.params[i] -= lr * adam_m[i] / (adam_v[i].sqrt() + ADAM_EPSILON);
            }
        }
        let validation_error = batch_gradient(&model, &validation, settings.threads).1;
        let line = format!(
            "epoch {epoch:3}: training error {:.6}, validation error {:.6}",
            train_error / train.len() as f32,
            validation_error / validation.len() as f32
        );
        eprintln!("{line}");
        log.push_str(&line);
        log.push('\n');
    }

    let net = quantise(&model, scale);
    let sample: Vec<&Entry> = validation.iter().take(10_000).collect();
    let rounding = mean_rounding_error(&model, &net, &sample, scale, &settings.data);
    eprintln!(
        "quantised: qa {}, qb {}; mean difference from the float network {rounding:.2} cp",
        net.qa, net.qb
    );
    fs::write(&settings.out, net.to_bytes())?;
    let notes = format!(
        "SoberChess NNUE, trained from random weights by `sober-chess nnue-train`.\n\
         data: {}\nhidden: {}\nepochs: {}\nbatch: {}\nlearning rate: {}\n\
         result weight: {}\nseed: {}\nscale: {scale:.1}\nqa: {}, qb: {}\n\
         mean quantisation difference: {rounding:.2} cp\n\n{log}",
        settings.data,
        settings.hidden,
        settings.epochs,
        settings.batch,
        settings.learning_rate,
        settings.result_weight,
        settings.seed,
        net.qa,
        net.qb,
    );
    fs::write(format!("{}.txt", settings.out), notes)?;
    eprintln!("wrote {} and {}.txt", settings.out, settings.out);
    Ok(())
}

/// A position as read, before the target is known (that needs `scale`).
struct Raw {
    ours: Box<[u16]>,
    theirs: Box<[u16]>,
    /// From White's side, as in the file.
    score: f64,
    result: f64,
    white_to_move: bool,
}

impl Raw {
    fn entry(self, scale: f32, result_weight: f32) -> Entry {
        // The file is from White's side; the network scores for the side to move.
        let (score, result) = if self.white_to_move {
            (self.score as f32, self.result as f32)
        } else {
            (-self.score as f32, 1.0 - self.result as f32)
        };
        let searched = sigmoid(score / scale);
        Entry {
            ours: self.ours,
            theirs: self.theirs,
            target: result_weight * result + (1.0 - result_weight) * searched,
        }
    }
}

fn load(path: &str) -> io::Result<(Vec<Raw>, Vec<Raw>, usize)> {
    let (mut train, mut skipped) = (Vec::new(), 0);
    for line in BufReader::new(File::open(path)?).lines() {
        match parse(&line?) {
            Some(raw) => train.push(raw),
            None => skipped += 1,
        }
    }
    let validation = train.split_off(train.len() - train.len() / VALIDATION_SHARE);
    Ok((train, validation, skipped))
}

fn parse(line: &str) -> Option<Raw> {
    let mut parts = line.split(" | ");
    let board = Board::from_fen(parts.next()?).ok()?;
    let score: f64 = parts.next()?.trim().parse().ok()?;
    let result: f64 = parts.next()?.trim().parse().ok()?;
    let us = board.side;
    let inputs = |view: Color| active_inputs(&board, view).map(|i| i as u16).collect();
    Some(Raw {
        ours: inputs(us),
        theirs: inputs(us.opposite()),
        score,
        result,
        white_to_move: us == Color::White,
    })
}

fn shuffle(entries: &mut [Entry], state: &mut u64) {
    for i in (1..entries.len()).rev() {
        let value;
        (*state, value) = split_mix(*state);
        entries.swap(i, value as usize % (i + 1));
    }
}

/// The summed gradient and summed error over `entries`, split across threads.
/// Each thread fills its own gradient vector; they're added at the end.
fn batch_gradient(model: &Model, entries: &[Entry], threads: usize) -> (Vec<f32>, f32) {
    let chunk = entries.len().div_ceil(threads.max(1)).max(1);
    let parts: Vec<(Vec<f32>, f32)> = thread::scope(|scope| {
        let handles: Vec<_> = entries
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    let mut grad = vec![0.0; model.params.len()];
                    let mut ours = vec![0.0; model.hidden];
                    let mut theirs = vec![0.0; model.hidden];
                    let err = part
                        .iter()
                        .map(|e| model.backward(e, &mut grad, &mut ours, &mut theirs))
                        .sum::<f32>();
                    (grad, err)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("training thread panicked"))
            .collect()
    });
    let mut total = vec![0.0; model.params.len()];
    let mut error = 0.0;
    for (grad, err) in parts {
        for (t, g) in total.iter_mut().zip(grad) {
            *t += g;
        }
        error += err;
    }
    (total, error)
}

/// Converts the float model to the integer network the engine runs.
///
/// `qa`: a hidden value's largest possible size is its bias plus its 32
/// largest first-layer weights (a position has at most 32 pieces). `qa` is
/// the largest scale that keeps that within `i16`, so no accumulator can
/// overflow, in any position or partway through an update.
///
/// `qb`: the output weights, converted to centipawns, scaled as far as `i16`
/// allows.
///
/// origin: derived — both from the `i16` range and the trained weights.
fn quantise(model: &Model, scale: f32) -> Network {
    let h = model.hidden;
    let p = &model.params;
    let largest_sum = (0..h)
        .map(|j| {
            let mut column: Vec<f32> = (0..INPUTS).map(|i| p[i * h + j].abs()).collect();
            column.sort_by(|a, b| b.total_cmp(a));
            p[model.b1_at() + j].abs() + column[..32].iter().sum::<f32>()
        })
        .fold(1.0f32, f32::max);
    let qa = ((f32::from(i16::MAX) / largest_sum).floor() as i32).clamp(1, i32::from(i16::MAX));

    let w2_cp: Vec<f32> = p[model.w2_at()..model.b2_at()]
        .iter()
        .map(|w| w * scale)
        .collect();
    let largest_w2 = w2_cp.iter().fold(1e-6f32, |m, w| m.max(w.abs()));
    let qb = ((f32::from(i16::MAX) / largest_w2).floor() as i32).max(1);

    let round16 = |x: f32| x.round() as i16;
    Network {
        hidden: h,
        qa,
        qb,
        w1: p[..model.b1_at()]
            .iter()
            .map(|w| round16(w * qa as f32))
            .collect(),
        b1: p[model.b1_at()..model.w2_at()]
            .iter()
            .map(|w| round16(w * qa as f32))
            .collect(),
        w2: w2_cp.iter().map(|w| round16(w * qb as f32)).collect(),
        b2: (f64::from(p[model.b2_at()] * scale) * f64::from(qa) * f64::from(qb)).round() as i64,
    }
}

/// Mean |float − integer| evaluation in centipawns over `sample`, re-read from
/// the data file (entries don't keep their boards).
fn mean_rounding_error(
    model: &Model,
    net: &Network,
    sample: &[&Entry],
    scale: f32,
    data: &str,
) -> f32 {
    // Same lines `load` kept, so position k here is validation entry k.
    let read = || -> Option<Vec<String>> {
        let file = File::open(data).ok()?;
        Some(BufReader::new(file).lines().map_while(Result::ok).collect())
    };
    let Some(lines) = read() else {
        return f32::NAN;
    };
    let kept: Vec<&String> = lines.iter().filter(|l| parse(l).is_some()).collect();
    let start = kept.len() - kept.len() / VALIDATION_SHARE;
    let boards: Vec<Board> = kept[start..]
        .iter()
        .take(sample.len())
        .filter_map(|l| Board::from_fen(l.split(" | ").next()?).ok())
        .collect();
    let (mut ours, mut theirs) = (vec![0.0; model.hidden], vec![0.0; model.hidden]);
    let total: f32 = sample
        .iter()
        .zip(&boards)
        .map(|(e, board)| {
            let float_cp = model.forward(e, &mut ours, &mut theirs) * scale;
            (float_cp - net.evaluate_board(board) as f32).abs()
        })
        .sum();
    total / sample.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(fen: &str, target: f32) -> Entry {
        let board = Board::from_fen(fen).unwrap();
        let inputs = |view: Color| active_inputs(&board, view).map(|i| i as u16).collect();
        Entry {
            ours: inputs(board.side),
            theirs: inputs(board.side.opposite()),
            target,
        }
    }

    #[test]
    fn gradient_matches_a_numerical_estimate() {
        let model = Model::random(8, 7);
        let e = entry(
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            0.8,
        );
        let mut grad = vec![0.0; model.params.len()];
        let (mut ours, mut theirs) = (vec![0.0; 8], vec![0.0; 8]);
        model.backward(&e, &mut grad, &mut ours, &mut theirs);
        // A few parameters of each kind that this position actually uses.
        let used_input = e.ours[0] as usize;
        let checks = [
            used_input * 8 + 3,
            model.b1_at() + 2,
            model.w2_at() + 5,
            model.b2_at(),
        ];
        for i in checks {
            let mut plus = Model {
                hidden: 8,
                params: model.params.clone(),
            };
            let mut minus = Model {
                hidden: 8,
                params: model.params.clone(),
            };
            let h = 1e-3;
            plus.params[i] += h;
            minus.params[i] -= h;
            let err = |m: &Model| {
                let (mut o, mut t) = (vec![0.0; 8], vec![0.0; 8]);
                (sigmoid(m.forward(&e, &mut o, &mut t)) - e.target).powi(2)
            };
            let numeric = (err(&plus) - err(&minus)) / (2.0 * h);
            assert!(
                (numeric - grad[i]).abs() < 1e-3,
                "param {i}: {numeric} vs {}",
                grad[i]
            );
        }
    }

    #[test]
    fn training_lowers_the_error_on_a_tiny_set() {
        let entries = vec![
            entry("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", 1.0),
            entry("3qk3/8/8/8/8/8/8/4K3 w - - 0 1", 0.0),
            entry("4k3/8/8/8/8/8/8/3QK3 b - - 0 1", 0.0),
            entry("3qk3/8/8/8/8/8/8/4K3 b - - 0 1", 1.0),
        ];
        let mut model = Model::random(8, 3);
        let before = batch_gradient(&model, &entries, 1).1;
        for _ in 0..300 {
            let (grad, _) = batch_gradient(&model, &entries, 2);
            for (p, g) in model.params.iter_mut().zip(grad) {
                *p -= 0.5 * g;
            }
        }
        let after = batch_gradient(&model, &entries, 1).1;
        assert!(after < before / 4.0, "{before} -> {after}");
    }

    #[test]
    fn quantised_network_agrees_with_the_float_one() {
        let model = Model::random(16, 5);
        let net = quantise(&model, 170.0);
        let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3";
        let e = entry(fen, 0.5);
        let (mut o, mut t) = (vec![0.0; 16], vec![0.0; 16]);
        let float_cp = model.forward(&e, &mut o, &mut t) * 170.0;
        let int_cp = net.evaluate_board(&Board::from_fen(fen).unwrap());
        assert!(
            (float_cp - int_cp as f32).abs() <= 2.0,
            "{float_cp} vs {int_cp}"
        );
    }
}
