//! The kernels of a [`CompiledModel`](super::CompiledModel): how a compiled node's elements are computed from its
//! parents' registers, and how its cotangent is pulled back to theirs.
//!
//! Every parent's registers come before its children's (and a kernel's temporaries just before its output), so the
//! operands and the output are disjoint slices of the registers, and likewise of the adjoints. The adjoints start
//! each evaluation at zero, so adding to one that hasn't received a cotangent yet sets it.

use crate::autodiff::{binary_derivatives_scalar, unary_derivative_scalar};
use crate::op::eval::{binary_f64, unary_f64};
use crate::op::scan_tape::ScanProgram;
use crate::op::{BinaryOp, UnaryOp};
use keanu_tensor::{DoubleTensor, special};

/// No register.
pub(super) const NONE: usize = usize::MAX;

/// Where an operand's elements come from, for the elements of an output.
#[derive(Clone, Debug)]
pub(super) enum Operand {
    /// The parent has the output's shape: element k (registers from the offset).
    Same(usize),
    /// The parent is one element, broadcast (its register).
    Scalar(usize),
    /// The parent is broadcast along some dimensions.
    Broadcast(Broadcast),
}

/// An operand broadcast to its kernel's output shape.
#[derive(Clone, Debug)]
pub(super) struct Broadcast {
    /// The parent's first register and number of elements.
    pub(super) at: usize,
    pub(super) parent_len: usize,
    /// The first register of the temporary holding the broadcast elements (NONE for a term's operand).
    pub(super) temporary: usize,
    /// The parent's element read by each output element.
    elements: Vec<usize>,
    /// The structure of `elements`, if it has one: rows of a fixed width, each of one element repeated (`stride` 0)
    /// or of consecutive elements (`stride` 1).
    rows: Option<(usize, usize)>,
}

impl Operand {
    /// The operand reading a parent of shape `from` broadcast to `to`; None if it doesn't broadcast to it.
    pub(super) fn new(from: &[usize], to: &[usize]) -> Option<Self> {
        if from == to {
            return Some(Operand::Same(NONE));
        }
        let len: usize = from.iter().product();
        if len == 1 {
            return Some(Operand::Scalar(NONE));
        }
        let positions = DoubleTensor::new(from, (0..len).map(|i| i as f64).collect())
            .ok()?
            .broadcast_to(to)
            .ok()?;
        let elements: Vec<usize> = positions.as_slice().iter().map(|&e| e as usize).collect();
        Some(Operand::Broadcast(Broadcast {
            at: NONE,
            parent_len: len,
            temporary: NONE,
            rows: rows(&elements, to),
            elements,
        }))
    }

    /// Fills in the parent's first register.
    pub(super) fn resolve(&mut self, offset: usize) {
        match self {
            Operand::Same(at) | Operand::Scalar(at) => *at = offset,
            Operand::Broadcast(b) => b.at = offset,
        }
    }

    /// The register holding the operand's element for output element k.
    #[inline]
    pub(super) fn register(&self, k: usize) -> usize {
        match self {
            Operand::Same(at) => at + k,
            Operand::Scalar(at) => *at,
            Operand::Broadcast(b) => b.at + b.elements[k],
        }
    }
}

/// The widest rows (over the trailing dimensions of `shape`) that are each one element repeated or consecutive
/// elements, as (width, stride).
fn rows(elements: &[usize], shape: &[usize]) -> Option<(usize, usize)> {
    (0..shape.len())
        .map(|first| shape[first..].iter().product::<usize>())
        .filter(|&width| width > 1)
        .find_map(|width| {
            [0, 1].into_iter().find_map(|stride| {
                elements
                    .chunks(width)
                    .all(|row| {
                        row.iter()
                            .enumerate()
                            .all(|(i, &e)| e == row[0] + stride * i)
                    })
                    .then_some((width, stride))
            })
        })
}

impl Broadcast {
    /// Writes the broadcast elements, given the parent's.
    pub(super) fn expand(&self, parent: &[f64], out: &mut [f64]) {
        match self.rows {
            Some((width, stride)) => {
                let starts = self.elements.iter().step_by(width);
                for (row, &start) in out.chunks_mut(width).zip(starts) {
                    if stride == 0 {
                        row.fill(parent[start]);
                    } else {
                        row.copy_from_slice(&parent[start..start + width]);
                    }
                }
            }
            None => {
                for (o, &e) in out.iter_mut().zip(&self.elements) {
                    *o = parent[e];
                }
            }
        }
    }

    /// Adds each broadcast element's contribution to the parent's element it came from, in order.
    pub(super) fn reduce(&self, contributions: &[f64], parent: &mut [f64]) {
        match self.rows {
            Some((width, stride)) => {
                let starts = self.elements.iter().step_by(width);
                for (row, &start) in contributions.chunks(width).zip(starts) {
                    if stride == 0 {
                        parent[start] = row.iter().fold(parent[start], |total, c| total + c);
                    } else {
                        add(&mut parent[start..start + width], row);
                    }
                }
            }
            None => {
                for (&c, &e) in contributions.iter().zip(&self.elements) {
                    parent[e] += c;
                }
            }
        }
    }
}

/// Adds `values` to `to`.
#[inline]
pub(super) fn add(to: &mut [f64], values: &[f64]) {
    for (t, v) in to.iter_mut().zip(values) {
        *t += v;
    }
}

/// How a compiled node computes its elements (into the registers from its offset).
#[derive(Clone, Debug)]
pub(super) enum Kernel {
    Unary {
        op: UnaryOp,
        x: usize,
    },
    Binary {
        op: BinaryOp,
        l: Operand,
        r: Operand,
    },
    /// The parent's elements in order.
    Identity {
        x: usize,
    },
    /// Element k is register `from[k]`, which is element `sources[k].1` of parent `sources[k].0`.
    Copy {
        from: Vec<usize>,
        sources: Vec<(usize, usize)>,
    },
    /// A scan whose body is all scalars, with its parents' first registers.
    Scan {
        program: ScanProgram,
        parents: Vec<usize>,
    },
}

/// An operand's elements.
#[derive(Clone, Copy)]
pub(super) enum View<'a> {
    Slice(&'a [f64]),
    Scalar(f64),
}

fn view<'a>(operand: &Operand, registers: &'a [f64], len: usize) -> View<'a> {
    match operand {
        Operand::Same(at) => View::Slice(&registers[*at..*at + len]),
        Operand::Scalar(at) => View::Scalar(registers[*at]),
        Operand::Broadcast(b) => View::Slice(&registers[b.temporary..b.temporary + len]),
    }
}

impl Kernel {
    /// The number of temporary registers the kernel needs just before its `len` output registers.
    pub(super) fn temporaries(&self, len: usize) -> usize {
        match self {
            Kernel::Binary { l, r, .. } => [l, r]
                .into_iter()
                .filter(|o| matches!(o, Operand::Broadcast(_)))
                .count()
                .saturating_mul(len),
            _ => 0,
        }
    }

    /// Computes the `len` registers from `out`. `trace` keeps a scan's registers for [`reverse`](Self::reverse).
    pub(super) fn forward(
        &self,
        registers: &mut [f64],
        out: usize,
        len: usize,
        trace: &mut Vec<f64>,
    ) {
        if let Kernel::Binary { l, r, .. } = self {
            for operand in [l, r] {
                if let Operand::Broadcast(b) = operand {
                    let (inputs, rest) = registers.split_at_mut(b.temporary);
                    b.expand(&inputs[b.at..b.at + b.parent_len], &mut rest[..len]);
                }
            }
        }
        let (input, output) = registers.split_at_mut(out);
        let result = &mut output[..len];
        match self {
            Kernel::Unary { op, x } => forward_unary(*op, &input[*x..*x + len], result),
            Kernel::Binary { op, l, r } => {
                let (l, r) = (view(l, input, len), view(r, input, len));
                match op {
                    BinaryOp::Add => forward_binary(l, r, result, |a, b| a + b),
                    BinaryOp::Sub => forward_binary(l, r, result, |a, b| a - b),
                    BinaryOp::Mul => forward_binary(l, r, result, |a, b| a * b),
                    BinaryOp::Div => forward_binary(l, r, result, |a, b| a / b),
                    BinaryOp::Pow => forward_binary(l, r, result, f64::powf),
                    op => forward_binary(l, r, result, |a, b| binary(*op, a, b)),
                }
            }
            Kernel::Identity { x } => result.copy_from_slice(&input[*x..*x + len]),
            Kernel::Copy { from, .. } => {
                for (r, &f) in result.iter_mut().zip(from) {
                    *r = input[f];
                }
            }
            Kernel::Scan { program, parents } => program.forward(input, parents, result, trace),
        }
    }

    /// Pulls the cotangent of the `len` adjoints from `out` back to each wanted parent: `parents` gives each one's
    /// first register, number of elements and whether it is wanted, `touched` whether its adjoints hold a
    /// cotangent already. Each parent's contribution is summed in output order and then added, as the general
    /// sweep does.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reverse(
        &self,
        registers: &[f64],
        adjoints: &mut [f64],
        out: usize,
        len: usize,
        parents: &[Parent],
        trace: &[f64],
        scratch: &mut Vec<f64>,
    ) {
        let y = &registers[out..out + len];
        let (lower, upper) = adjoints.split_at_mut(out);
        let g = &upper[..len];
        // a nonfinite value whose cotangent is exactly zero sends zeros to its parents
        let finite = y.iter().fold(true, |all, v| all & v.is_finite());
        if !finite && g.iter().all(|&g| g == 0.0) {
            return;
        }
        match self {
            Kernel::Unary { op, x } => {
                if parents[0].wanted {
                    reverse_unary(
                        *op,
                        g,
                        &registers[*x..*x + len],
                        y,
                        &mut lower[*x..*x + len],
                    );
                }
            }
            Kernel::Binary { op, l, r } => {
                let views = (view(l, registers, len), view(r, registers, len));
                // the left operand's contribution, then the right's
                macro_rules! pull {
                    ($dl:expr, $dr:expr) => {{
                        pull_back(lower, l, &parents[0], g, views, y, scratch, $dl);
                        pull_back(lower, r, &parents[1], g, views, y, scratch, $dr);
                    }};
                }
                match op {
                    // the general rules pass the cotangent through (or negate it) rather than multiplying
                    BinaryOp::Add => pull!(|g, _, _, _| g, |g, _, _, _| g),
                    BinaryOp::Sub => pull!(|g, _, _, _| g, |g: f64, _, _, _| -g),
                    BinaryOp::Mul => {
                        pull!(|g: f64, _, r: f64, _| g * r, |g: f64, l: f64, _, _| g * l)
                    }
                    BinaryOp::Div => pull!(
                        |g: f64, _, r: f64, _| g * (1.0 / r),
                        |g: f64, l: f64, r: f64, _| g * (-l / (r * r))
                    ),
                    op => {
                        let d = |l, r, y| {
                            binary_derivatives_scalar(*op, l, r, y).unwrap_or((f64::NAN, f64::NAN))
                        };
                        pull!(|g: f64, l, r, y| g * d(l, r, y).0, |g: f64, l, r, y| g * d(
                            l, r, y
                        )
                        .1)
                    }
                }
            }
            Kernel::Identity { x } => {
                if parents[0].wanted {
                    add(&mut lower[*x..*x + len], g);
                }
            }
            Kernel::Copy { from, sources } => {
                // from one parent (a gather's indices have no registers) without a cotangent yet
                let (parent, rest) = (parents[0], &parents[1..]);
                if !parent.touched && rest.iter().all(|p| p.at == NONE) {
                    if parent.wanted {
                        for (&f, &g) in from.iter().zip(g) {
                            lower[f] += g;
                        }
                    }
                    return;
                }
                let total = parents.iter().map(|p| p.len).sum();
                scratch.clear();
                scratch.resize(total, 0.0);
                let starts: smallvec::SmallVec<[usize; 4]> = parents
                    .iter()
                    .scan(0, |next, p| Some(std::mem::replace(next, *next + p.len)))
                    .collect();
                for (&(parent, element), &g) in sources.iter().zip(g) {
                    scratch[starts[parent] + element] += g;
                }
                for (p, &start) in parents.iter().zip(&starts) {
                    if p.wanted {
                        add(
                            &mut lower[p.at..p.at + p.len],
                            &scratch[start..start + p.len],
                        );
                    }
                }
            }
            Kernel::Scan { program, .. } => program.reverse(trace, g, scratch, |i, step, value| {
                if parents[i].wanted {
                    lower[parents[i].at + step] += value;
                }
            }),
        }
    }
}

/// A parent of a kernel in the reverse pass.
#[derive(Clone, Copy, Debug)]
pub(super) struct Parent {
    pub(super) at: usize,
    pub(super) len: usize,
    /// Whether it takes a cotangent.
    pub(super) wanted: bool,
    /// Whether its adjoints hold one already.
    pub(super) touched: bool,
}

/// Adds a binary kernel's contributions `f(g, l, r, y)` for one of its operands to its adjoints.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn pull_back(
    lower: &mut [f64],
    operand: &Operand,
    parent: &Parent,
    g: &[f64],
    (l, r): (View<'_>, View<'_>),
    y: &[f64],
    scratch: &mut Vec<f64>,
    f: impl Fn(f64, f64, f64, f64) -> f64 + Copy,
) {
    if !parent.wanted {
        return;
    }
    let len = g.len();
    match operand {
        Operand::Same(at) => {
            let to = &mut lower[*at..*at + len];
            each(g, l, r, y, |k, c| to[k] += c, f);
        }
        Operand::Scalar(at) => {
            let mut total = 0.0;
            each(g, l, r, y, |_, c| total += c, f);
            lower[*at] += total;
        }
        Operand::Broadcast(b) => {
            let (low, rest) = lower.split_at_mut(b.temporary);
            let contributions = &mut rest[..len];
            each(g, l, r, y, |k, c| contributions[k] = c, f);
            let to = &mut low[b.at..b.at + b.parent_len];
            if parent.touched {
                scratch.clear();
                scratch.resize(b.parent_len, 0.0);
                b.reduce(contributions, scratch);
                add(to, scratch);
            } else {
                b.reduce(contributions, to);
            }
        }
    }
}

/// Calls `sink(k, f(g, l, r, y))` for every element k in order, with a loop per kind of operand so that each can be
/// vectorised.
#[inline(always)]
fn each(
    g: &[f64],
    l: View<'_>,
    r: View<'_>,
    y: &[f64],
    mut sink: impl FnMut(usize, f64),
    f: impl Fn(f64, f64, f64, f64) -> f64,
) {
    let len = g.len();
    let y = &y[..len];
    match (l, r) {
        (View::Slice(l), View::Slice(r)) => {
            let (l, r) = (&l[..len], &r[..len]);
            for k in 0..len {
                sink(k, f(g[k], l[k], r[k], y[k]));
            }
        }
        (View::Slice(l), View::Scalar(r)) => {
            let l = &l[..len];
            for k in 0..len {
                sink(k, f(g[k], l[k], r, y[k]));
            }
        }
        (View::Scalar(l), View::Slice(r)) => {
            let r = &r[..len];
            for k in 0..len {
                sink(k, f(g[k], l, r[k], y[k]));
            }
        }
        (View::Scalar(l), View::Scalar(r)) => {
            for k in 0..len {
                sink(k, f(g[k], l, r, y[k]));
            }
        }
    }
}

#[inline(always)]
fn forward_binary(l: View<'_>, r: View<'_>, result: &mut [f64], f: impl Fn(f64, f64) -> f64) {
    let len = result.len();
    match (l, r) {
        (View::Slice(l), View::Slice(r)) => {
            let (l, r) = (&l[..len], &r[..len]);
            for k in 0..len {
                result[k] = f(l[k], r[k]);
            }
        }
        (View::Slice(l), View::Scalar(r)) => {
            for (o, &l) in result.iter_mut().zip(l) {
                *o = f(l, r);
            }
        }
        (View::Scalar(l), View::Slice(r)) => {
            for (o, &r) in result.iter_mut().zip(r) {
                *o = f(l, r);
            }
        }
        (View::Scalar(l), View::Scalar(r)) => result.fill(f(l, r)),
    }
}

fn forward_unary(op: UnaryOp, x: &[f64], result: &mut [f64]) {
    // one loop per op, so that each is inlined (and vectorised where it can be)
    macro_rules! apply {
        ($f:expr) => {
            for (r, &x) in result.iter_mut().zip(x) {
                *r = $f(x);
            }
        };
    }
    match op {
        UnaryOp::Neg => apply!(|x: f64| -x),
        UnaryOp::Abs => apply!(f64::abs),
        UnaryOp::Reciprocal => apply!(|x: f64| 1.0 / x),
        UnaryOp::Exp => apply!(f64::exp),
        UnaryOp::ExpM1 => apply!(f64::exp_m1),
        UnaryOp::Ln => apply!(f64::ln),
        UnaryOp::Ln1p => apply!(f64::ln_1p),
        UnaryOp::Sqrt => apply!(f64::sqrt),
        UnaryOp::Sin => apply!(f64::sin),
        UnaryOp::Cos => apply!(f64::cos),
        UnaryOp::Tanh => apply!(f64::tanh),
        UnaryOp::Sigmoid => apply!(|x: f64| 1.0 / (1.0 + (-x).exp())),
        UnaryOp::LnGamma => apply!(special::ln_gamma),
        UnaryOp::Softplus => apply!(special::softplus),
        UnaryOp::Logit => apply!(special::logit),
        UnaryOp::Log1mExp => apply!(special::log1mexp),
        op => apply!(|x| unary(op, x)),
    }
}

fn reverse_unary(op: UnaryOp, g: &[f64], x: &[f64], y: &[f64], to: &mut [f64]) {
    let len = g.len();
    let (x, y, to) = (&x[..len], &y[..len], &mut to[..len]);
    // one loop per op, with the derivative formed as the tensor rule forms it
    macro_rules! apply {
        ($d:expr) => {
            for k in 0..len {
                to[k] += g[k] * $d(x[k], y[k]);
            }
        };
    }
    match op {
        UnaryOp::Neg => apply!(|_, _| -1.0),
        UnaryOp::Exp => apply!(|_, y: f64| y),
        UnaryOp::Ln => apply!(|x: f64, _| 1.0 / x),
        UnaryOp::Ln1p => apply!(|x: f64, _| 1.0 / (1.0 + x)),
        UnaryOp::Sqrt => apply!(|_, y: f64| 0.5 / y),
        UnaryOp::Tanh => apply!(|_, y: f64| 1.0 - y * y),
        UnaryOp::Sigmoid => apply!(|_, y: f64| y * (1.0 - y)),
        UnaryOp::Reciprocal => apply!(|_, y: f64| -y * y),
        op => apply!(|x, y| unary_derivative_scalar(op, x, y).unwrap_or(f64::NAN)),
    }
}

fn unary(op: UnaryOp, x: f64) -> f64 {
    unary_f64(op, &DoubleTensor::scalar(x)).as_slice()[0]
}

fn binary(op: BinaryOp, l: f64, r: f64) -> f64 {
    binary_f64(op, &DoubleTensor::scalar(l), &DoubleTensor::scalar(r))
        .ok()
        .flatten()
        .map_or(f64::NAN, |t| t.as_slice()[0])
}
