//! A fast path for scans whose body is all scalars: the body compiled once into a list of instructions over one
//! `f64` register per body node, evaluated and differentiated without building tensors or states.
//!
//! It computes exactly what the general path does (the same element functions and derivatives, in the same
//! order), including the reverse sweep's rules: only nodes that receive a cotangent are visited, a node's
//! cotangents are summed in decreasing order of the nodes they come from, and a node with a nonfinite value whose
//! cotangent is exactly zero (a masked-out branch) sends zeros to its parents rather than 0 × ∞.

use super::eval::{binary_f64, unary_f64};
use super::{BinaryOp, Op, UnaryOp};
use crate::autodiff::{binary_derivatives_scalar, unary_derivative_scalar};
use crate::graph::{Graph, NodeId};
use keanu_tensor::DoubleTensor;

/// One body node's computation, writing register `out`.
#[derive(Clone, Copy, Debug)]
enum Instruction {
    Unary {
        op: UnaryOp,
        x: usize,
        out: usize,
    },
    Binary {
        op: BinaryOp,
        l: usize,
        r: usize,
        out: usize,
    },
    Copy {
        x: usize,
        out: usize,
    },
}

/// A scan body of scalars, compiled.
#[derive(Clone, Debug)]
pub(super) struct ScalarTape {
    instructions: Vec<Instruction>,
    /// The registers holding the body's constant nodes' values, and those values.
    constants: Vec<(usize, f64)>,
    registers: usize,
}

impl ScalarTape {
    /// The tape of a body if every node is an f64 scalar computed by a differentiable unary or binary op, a proxy
    /// or a constant, and every one of `step_nodes` is differentiable; None otherwise.
    pub(super) fn compile(graph: &Graph, step_nodes: &[NodeId]) -> Option<Self> {
        let mut constants = Vec::new();
        for id in graph.ids() {
            let node = &graph[id];
            if node.dtype != crate::value::DType::F64 || !node.shape.is_empty() {
                return None;
            }
            if let Op::Constant(value) = &node.op {
                let crate::value::Value::F64(t) = value else {
                    return None;
                };
                constants.push((id.0, *t.as_slice().first()?));
            }
        }
        let mut instructions = Vec::with_capacity(step_nodes.len());
        for &id in step_nodes {
            let node = &graph[id];
            let p = |i: usize| node.parents.get(i).map(|p| p.0);
            instructions.push(match &node.op {
                Op::Unary(op) => {
                    // the general reverse sweep stops at these (they aren't differentiable)
                    if matches!(
                        op,
                        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Sign
                    ) || node.parents.len() != 1
                    {
                        return None;
                    }
                    Instruction::Unary {
                        op: *op,
                        x: p(0)?,
                        out: id.0,
                    }
                }
                Op::Binary(op) => {
                    if matches!(op, BinaryOp::Rem) || node.parents.len() != 2 {
                        return None;
                    }
                    Instruction::Binary {
                        op: *op,
                        l: p(0)?,
                        r: p(1)?,
                        out: id.0,
                    }
                }
                Op::Proxy if node.parents.len() == 1 => Instruction::Copy {
                    x: p(0)?,
                    out: id.0,
                },
                _ => return None,
            });
        }
        Some(Self {
            instructions,
            constants,
            registers: graph.len(),
        })
    }

    /// Fresh registers, holding the body's constants.
    pub(super) fn registers(&self) -> Vec<f64> {
        let mut registers = vec![0.0; self.registers];
        for &(r, v) in &self.constants {
            registers[r] = v;
        }
        registers
    }

    /// Runs one step: the inputs must already be in their registers.
    pub(super) fn forward(&self, registers: &mut [f64]) {
        for instruction in &self.instructions {
            match *instruction {
                Instruction::Unary { op, x, out } => {
                    registers[out] = unary(op, registers[x]);
                }
                Instruction::Binary { op, l, r, out } => {
                    registers[out] = binary(op, registers[l], registers[r]);
                }
                Instruction::Copy { x, out } => registers[out] = registers[x],
            }
        }
    }

    /// The reverse sweep of one step, after [`forward`](Self::forward) at that step: from the cotangent `seed` at
    /// register `output`, accumulates cotangents into `adjoints` (with `touched` marking the registers that
    /// received one). Instructions write to non-input registers only, so the inputs' cotangents are left in
    /// `adjoints` for the caller; every other register's slot is cleared as it is visited.
    pub(super) fn reverse(
        &self,
        registers: &[f64],
        adjoints: &mut [f64],
        touched: &mut [bool],
        output: usize,
        seed: f64,
    ) {
        adjoints[output] = seed;
        touched[output] = true;
        for instruction in self.instructions.iter().rev() {
            let out = match *instruction {
                Instruction::Unary { out, .. }
                | Instruction::Binary { out, .. }
                | Instruction::Copy { out, .. } => out,
            };
            if !std::mem::take(&mut touched[out]) {
                continue;
            }
            let g = std::mem::take(&mut adjoints[out]);
            let y = registers[out];
            let masked = !y.is_finite() && g == 0.0;
            match *instruction {
                Instruction::Unary { op, x, .. } => {
                    let d = if masked {
                        0.0
                    } else {
                        g * unary_derivative_scalar(op, registers[x], y).unwrap_or(f64::NAN)
                    };
                    add(adjoints, touched, x, d);
                }
                Instruction::Binary { op, l, r, .. } => {
                    let (dl, dr) = if masked {
                        (0.0, 0.0)
                    } else {
                        let (dl, dr) = binary_derivatives_scalar(op, registers[l], registers[r], y)
                            .unwrap_or((f64::NAN, f64::NAN));
                        (g * dl, g * dr)
                    };
                    add(adjoints, touched, l, dl);
                    add(adjoints, touched, r, dr);
                }
                Instruction::Copy { x, .. } => {
                    add(adjoints, touched, x, if masked { 0.0 } else { g })
                }
            }
        }
    }
}

fn add(adjoints: &mut [f64], touched: &mut [bool], at: usize, value: f64) {
    if touched[at] {
        adjoints[at] += value;
    } else {
        adjoints[at] = value;
        touched[at] = true;
    }
}

fn unary(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Exp => x.exp(),
        UnaryOp::Ln => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        _ => unary_f64(op, &DoubleTensor::scalar(x)).as_slice()[0],
    }
}

fn binary(op: BinaryOp, l: f64, r: f64) -> f64 {
    match op {
        BinaryOp::Add => l + r,
        BinaryOp::Sub => l - r,
        BinaryOp::Mul => l * r,
        BinaryOp::Div => l / r,
        _ => binary_f64(op, &DoubleTensor::scalar(l), &DoubleTensor::scalar(r))
            .ok()
            .flatten()
            .map_or(f64::NAN, |t| t.as_slice()[0]),
    }
}

/// One instruction of a step's reverse sweep, planned: which of its operands take a cotangent, and whether theirs is
/// the first they receive (it is set rather than added).
#[derive(Clone, Copy, Debug)]
struct Reverse {
    instruction: Instruction,
    first: [bool; 2],
}

/// A scan on a [`ScalarTape`], run over registers: the steps' registers are kept from the forward pass for the
/// reverse pass, whose order is planned (which registers receive a cotangent doesn't depend on their values). It
/// computes exactly what the scan's `tape_outputs` and `tape_vjp` do.
#[derive(Clone, Debug)]
pub(crate) struct ScanProgram {
    tape: ScalarTape,
    /// The registers before a step: the body's constants in place.
    template: Vec<f64>,
    reverse: Vec<Reverse>,
    carry: usize,
    xs: Vec<usize>,
    constants: Vec<usize>,
    output: usize,
    /// Whether the body's carry, and each per-step input and constant, receives a cotangent.
    carry_touched: bool,
    xs_touched: Vec<bool>,
    constants_touched: Vec<bool>,
}

impl ScanProgram {
    pub(super) fn new(
        tape: &ScalarTape,
        carry: NodeId,
        xs: &[NodeId],
        constants: &[NodeId],
        output: NodeId,
    ) -> Option<Self> {
        let outs = |i: &Instruction| match *i {
            Instruction::Unary { out, .. }
            | Instruction::Binary { out, .. }
            | Instruction::Copy { out, .. } => out,
        };
        // an output that is an input or a constant is left to the general code
        if !tape.instructions.iter().any(|i| outs(i) == output.0) {
            return None;
        }
        let mut touched = vec![false; tape.registers];
        touched[output.0] = true;
        let mut reverse = Vec::new();
        for &instruction in tape.instructions.iter().rev() {
            if !touched[outs(&instruction)] {
                continue;
            }
            let mut first = |at: usize| !std::mem::replace(&mut touched[at], true);
            let first = match instruction {
                Instruction::Unary { x, .. } | Instruction::Copy { x, .. } => [first(x), false],
                Instruction::Binary { l, r, .. } => [first(l), first(r)],
            };
            reverse.push(Reverse { instruction, first });
        }
        Some(Self {
            template: tape.registers(),
            reverse,
            carry: carry.0,
            xs: xs.iter().map(|x| x.0).collect(),
            constants: constants.iter().map(|c| c.0).collect(),
            output: output.0,
            carry_touched: touched[carry.0],
            xs_touched: xs.iter().map(|x| touched[x.0]).collect(),
            constants_touched: constants.iter().map(|c| touched[c.0]).collect(),
            tape: tape.clone(),
        })
    }

    /// Whether a parent (the initial carry, the per-step inputs, then the constants) receives a cotangent from a
    /// scan of at least one step.
    pub(crate) fn reaches(&self, parent: usize) -> bool {
        let xs = self.xs.len();
        match parent {
            0 => self.carry_touched,
            i if i <= xs => self.xs_touched[i - 1],
            i => self.constants_touched[i - 1 - xs],
        }
    }

    /// Runs the steps, writing one output each, with the parents' values in `input` from the registers `parents`.
    /// Leaves every step's registers in `trace`.
    pub(crate) fn forward(
        &self,
        input: &[f64],
        parents: &[usize],
        out: &mut [f64],
        trace: &mut Vec<f64>,
    ) {
        let width = self.template.len();
        trace.clear();
        trace.resize(width * out.len(), 0.0);
        let (xs, constants) = parents[1..].split_at(self.xs.len());
        let mut template = self.template.clone();
        for (&c, &at) in self.constants.iter().zip(constants) {
            template[c] = input[at];
        }
        let mut carry = input[parents[0]];
        for ((step, o), registers) in out
            .iter_mut()
            .enumerate()
            .zip(trace.chunks_exact_mut(width))
        {
            registers.copy_from_slice(&template);
            registers[self.carry] = carry;
            for (&x, &at) in self.xs.iter().zip(xs) {
                registers[x] = input[at + step];
            }
            self.tape.forward(registers);
            carry = registers[self.output];
            *o = carry;
        }
    }

    /// Pulls the outputs' cotangents `g` back through the steps of [`forward`](Self::forward)'s `trace`, calling
    /// `add(parent, element, contribution)` once for every element of a parent that receives one.
    pub(crate) fn reverse(
        &self,
        trace: &[f64],
        g: &[f64],
        adjoints: &mut Vec<f64>,
        mut add: impl FnMut(usize, usize, f64),
    ) {
        if g.is_empty() {
            return;
        }
        let width = self.template.len();
        adjoints.clear();
        adjoints.resize(width + self.constants.len(), 0.0);
        let (adjoints, totals) = adjoints.split_at_mut(width);
        let mut carry = None;
        for (step, (registers, &g)) in trace.chunks_exact(width).zip(g).enumerate().rev() {
            adjoints[self.output] = match carry {
                Some(c) => g + c,
                None => g,
            };
            for Reverse { instruction, first } in &self.reverse {
                match *instruction {
                    Instruction::Unary { op, x, out } => {
                        let (g, y) = (adjoints[out], registers[out]);
                        let d = if masked(g, y) {
                            0.0
                        } else {
                            g * unary_derivative_scalar(op, registers[x], y).unwrap_or(f64::NAN)
                        };
                        adjoints[x] = if first[0] { d } else { adjoints[x] + d };
                    }
                    Instruction::Binary { op, l, r, out } => {
                        let (g, y) = (adjoints[out], registers[out]);
                        let (dl, dr) = if masked(g, y) {
                            (0.0, 0.0)
                        } else {
                            match op {
                                BinaryOp::Add => (g, g),
                                BinaryOp::Sub => (g, -g),
                                BinaryOp::Mul => (g * registers[r], g * registers[l]),
                                op => {
                                    let (dl, dr) = binary_derivatives_scalar(
                                        op,
                                        registers[l],
                                        registers[r],
                                        y,
                                    )
                                    .unwrap_or((f64::NAN, f64::NAN));
                                    (g * dl, g * dr)
                                }
                            }
                        };
                        adjoints[l] = if first[0] { dl } else { adjoints[l] + dl };
                        adjoints[r] = if first[1] { dr } else { adjoints[r] + dr };
                    }
                    Instruction::Copy { x, out } => {
                        let (g, y) = (adjoints[out], registers[out]);
                        let d = if masked(g, y) { 0.0 } else { g };
                        adjoints[x] = if first[0] { d } else { adjoints[x] + d };
                    }
                }
            }
            if self.carry_touched {
                carry = Some(adjoints[self.carry]);
            }
            for (i, (&x, &touched)) in self.xs.iter().zip(&self.xs_touched).enumerate() {
                if touched {
                    add(1 + i, step, adjoints[x]);
                }
            }
            for (total, &c) in totals.iter_mut().zip(&self.constants) {
                *total += adjoints[c];
            }
        }
        if let Some(c) = carry {
            add(0, 0, c);
        }
        let first = 1 + self.xs.len();
        for (i, (&total, &touched)) in totals.iter().zip(&self.constants_touched).enumerate() {
            if touched {
                add(first + i, 0, total);
            }
        }
    }
}

/// Whether a node's cotangent is masked out: a nonfinite value with a cotangent of exactly zero.
fn masked(g: f64, y: f64) -> bool {
    !y.is_finite() && g == 0.0
}
