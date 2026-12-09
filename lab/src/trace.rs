//! Receives the engine's `lab!` hooks (src/search.rs, src/eval.rs) and keeps:
//! - the search tree of every iterative-deepening iteration, node by node;
//! - the terms of one evaluation, when one is being traced.
//!
//! Hooks arrive in call order, so the tree is built in preorder with a stack.

use std::cell::RefCell;

use crate::moves::Move;
use crate::piece::Color;

/// Stop recording past this many nodes (the search itself carries on).
pub const NODE_LIMIT: usize = 400_000;
pub const NONE: u32 = u32::MAX;

pub struct Node {
    pub parent: u32,
    pub first_child: u32,
    pub last_child: u32,
    pub next_sibling: u32,
    /// The move that led here, how it was ordered and how it was searched.
    pub mv: Option<Move>,
    pub order: i32,
    pub edge: &'static str,
    /// A quiescence node.
    pub qs: bool,
    /// A main-search node at depth 0 that handed over to quiescence.
    pub horizon: bool,
    pub ply: usize,
    pub depth: i32,
    pub alpha: i32,
    pub beta: i32,
    pub score: i32,
    pub note: &'static str,
    /// Nodes in this subtree, itself included.
    pub size: u32,
    pub done: bool,
}

pub struct Iteration {
    pub depth: i32,
    pub root: u32,
}

#[derive(Default)]
pub struct Tree {
    pub nodes: Vec<Node>,
    pub iterations: Vec<Iteration>,
    pub truncated: bool,
    pub recording: bool,
    /// (node id, frame is a negamax-to-quiescence hand-over of the node below it)
    stack: Vec<(u32, bool)>,
    pending: Option<(Move, i32, &'static str)>,
}

#[derive(Clone)]
pub struct EvalTerm {
    pub name: &'static str,
    pub square: Option<usize>,
    pub color: Color,
    pub mg: i32,
    pub eg: i32,
}

#[derive(Default)]
pub struct EvalTrace {
    pub terms: Vec<EvalTerm>,
    pub phase: i32,
    pub mg: i32,
    pub eg: i32,
    pub blended: i32,
    /// White's-view score after the mop-up bonus, when it applied.
    pub after_mop_up: Option<i32>,
}

thread_local! {
    pub static TREE: RefCell<Tree> = RefCell::new(Tree::default());
    pub static EVAL: RefCell<Option<EvalTrace>> = const { RefCell::new(None) };
}

// --- search hooks ----------------------------------------------------------

pub fn iteration(depth: i32) {
    TREE.with_borrow_mut(|t| {
        if t.recording {
            t.iterations.push(Iteration { depth, root: NONE });
            t.stack.clear();
            t.pending = None;
        }
    });
}

pub fn edge(m: Move, order: i32, kind: &'static str) {
    TREE.with_borrow_mut(|t| t.pending = Some((m, order, kind)));
}

pub fn enter(qs: bool, ply: usize, depth: i32, alpha: i32, beta: i32) {
    TREE.with_borrow_mut(|t| {
        if !t.recording {
            return;
        }
        let pending = t.pending.take();
        let top = t.stack.last().map(|&(id, _)| id);

        // negamax at depth 0 calls quiescence on the same position: same node.
        if qs && pending.is_none() {
            if let Some(id) = top {
                if id != NONE {
                    t.nodes[id as usize].horizon = true;
                }
                t.stack.push((id, true));
                return;
            }
        }
        if t.nodes.len() >= NODE_LIMIT || top == Some(NONE) {
            t.truncated |= t.nodes.len() >= NODE_LIMIT;
            t.stack.push((NONE, false));
            return;
        }

        let id = t.nodes.len() as u32;
        let parent = top.unwrap_or(NONE);
        let (mv, order, edge) = match pending {
            Some((m, o, e)) => (Some(m), o, e),
            None => (None, 0, "root"),
        };
        t.nodes.push(Node {
            parent,
            first_child: NONE,
            last_child: NONE,
            next_sibling: NONE,
            mv,
            order,
            edge,
            qs,
            horizon: false,
            ply,
            depth,
            alpha,
            beta,
            score: 0,
            note: "",
            size: 1,
            done: false,
        });
        if parent == NONE {
            if let Some(it) = t.iterations.last_mut() {
                it.root = id;
            }
        } else {
            let p = &mut t.nodes[parent as usize];
            let prev = p.last_child;
            p.last_child = id;
            if prev == NONE {
                p.first_child = id;
            } else {
                t.nodes[prev as usize].next_sibling = id;
            }
        }
        t.stack.push((id, false));
    });
}

pub fn note(text: &'static str) {
    TREE.with_borrow_mut(|t| {
        if let Some(&(id, _)) = t.stack.last() {
            if id != NONE {
                t.nodes[id as usize].note = text;
            }
        }
    });
}

pub fn exit(score: i32) {
    TREE.with_borrow_mut(|t| {
        let Some((id, handover)) = t.stack.pop() else {
            return;
        };
        if id == NONE || handover {
            return;
        }
        let len = t.nodes.len() as u32;
        let n = &mut t.nodes[id as usize];
        n.score = score;
        n.size = len - id;
        n.done = true;
    });
}

// --- eval hooks ------------------------------------------------------------

pub fn eval_term(name: &'static str, square: Option<usize>, color: Color, mg: i32, eg: i32) {
    EVAL.with_borrow_mut(|e| {
        if let Some(e) = e {
            e.terms.push(EvalTerm {
                name,
                square,
                color,
                mg,
                eg,
            });
        }
    });
}

pub fn eval_blend(phase: i32, mg: i32, eg: i32, score: i32) {
    EVAL.with_borrow_mut(|e| {
        if let Some(e) = e {
            (e.phase, e.mg, e.eg, e.blended) = (phase, mg, eg, score);
        }
    });
}

pub fn eval_mop_up(score: i32) {
    EVAL.with_borrow_mut(|e| {
        if let Some(e) = e {
            e.after_mop_up = Some(score);
        }
    });
}
