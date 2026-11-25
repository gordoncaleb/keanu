//! The joint log probability and its gradient as a compiled program, for gradient-based samplers that evaluate it
//! many times at different values of the same latents.
//!
//! The general path ([`Parameterisation::log_prob_and_gradient`](crate::Parameterisation::log_prob_and_gradient))
//! sets the latents in the state, cascades to their deterministic descendants, then sweeps back through the graph,
//! building and dropping a tensor (or several) at every node every time. A [`CompiledModel`] plans that work once:
//!
//! - nodes that don't depend on the latents are read from the state as they are (and those computed from constants
//!   alone are computed once);
//! - the nodes that do are given registers, one `f64` per element, reused from one evaluation to the next.
//!   Element-wise unary and binary ops, gathers along constant indices, the ops that only move elements and scans
//!   of scalars are kernels over the registers. Every other op runs through its general rules on tensors made from
//!   the registers;
//! - the terms of the commonest families are computed from the registers too; every other probabilistic node's term
//!   and gradient parts come from its distribution's general code.
//!
//! The results are exactly the general path's: the same element functions and derivatives, the log probability
//! summed in the same order, and each node's cotangent accumulated in the same order, including the reverse
//! sweep's rules for which nodes are visited and for masked-out nonfinite values.

mod kernel;
mod terms;

use crate::autodiff::{is_differentiable, masked_out, scalar_vjp, vjp};
use crate::error::{GraphError, Result};
use crate::graph::{Graph, NodeId};
use crate::logprob::{
    LogProbGradient, Weights, scale_parts, sum_to_shape, term_and_parts, weight_of, weighted_term,
};
use crate::model::Model;
use crate::op::eval::eval;
use crate::op::{BinaryOp, Op, ReduceOp, UnaryOp};
use crate::state::State;
use crate::value::{DType, Value};
use keanu_tensor::DoubleTensor;
use kernel::{Kernel, NONE, Operand, Parent};
use terms::RegisterTerm;

/// A probabilistic node's (or factor's) term of the log probability.
#[derive(Clone, Debug)]
enum Term {
    /// By its distribution's general code.
    General(NodeId),
    /// From the registers.
    Registers(RegisterTerm),
}

/// A node that depends on the latents, computed in order.
#[derive(Clone, Debug)]
enum Item {
    /// Compiled into a kernel.
    Compiled { node: NodeId, kernel: usize },
    /// Computed by the op's general rules.
    General { node: NodeId },
}

/// The joint log probability of a model and its gradient with respect to some of its continuous latents, compiled
/// for one state's observed values and the values of the other latents. See the [module documentation](self).
///
/// Build one with [`CompiledModel::new`] and evaluate it with
/// [`Parameterisation::log_prob_and_gradient_compiled`](crate::Parameterisation::log_prob_and_gradient_compiled).
/// It reads every node that doesn't depend on the latents from the state it is given at each evaluation, so the
/// state must keep the values the model was compiled with for its observed nodes (the other latents may change).
/// It keeps its working memory between evaluations: one per thread.
#[derive(Debug)]
pub struct CompiledModel<'m> {
    model: &'m Model,
    latents: Vec<NodeId>,
    /// Each node's first register (NONE if it has none) and number of elements.
    offsets: Vec<usize>,
    lens: Vec<usize>,
    /// Whether each node depends on the latents (the latents included).
    dynamic: Vec<bool>,
    /// Whether each node takes a cotangent in the reverse pass, and from the terms: as the general path, not a
    /// constant or a node that isn't f64 (or differentiable), nor one that doesn't depend on the latents.
    wanted: Vec<bool>,
    seeded: Vec<bool>,
    /// Each latent's index (NONE for the other nodes).
    latent_index: Vec<usize>,
    /// The values of the nodes without one in the state that are computed from constants alone.
    folded: Vec<Option<Value>>,
    items: Vec<Item>,
    kernels: Vec<Kernel>,
    /// Each kernel's parents, for the reverse pass.
    kernel_parents: Vec<Vec<Parent>>,
    terms: Vec<Term>,
    /// The nodes that don't depend on the latents but are read from registers, loaded into them at each evaluation
    /// (constants are loaded once).
    loads: Vec<NodeId>,
    /// The first register after the loaded nodes': from there on they belong to nodes that depend on the latents.
    first_dynamic: usize,
    // working memory
    registers: Vec<f64>,
    adjoints: Vec<f64>,
    /// Whether each node has received a cotangent in the current reverse pass.
    touched: Vec<bool>,
    /// The values of the dependent nodes as tensors, made when general code needs them.
    values: Vec<Option<Value>>,
    scratch: Vec<f64>,
    parts: Vec<f64>,
    /// Each scan kernel's registers at every step, from the forward pass.
    traces: Vec<Vec<f64>>,
    /// Each latent's derivative of its own term, in its registers, and whether it has one.
    direct: Vec<f64>,
    has_direct: Vec<bool>,
    /// Each latent's gradient, in its registers, and whether it has one.
    gradient: Vec<f64>,
    has_gradient: Vec<bool>,
}

impl<'m> CompiledModel<'m> {
    /// Compiles the model's joint log probability as a function of the continuous latents `latents` (the
    /// others held at their values in the state). None if the model has an observed deterministic node (whose
    /// observation must be checked against its computed value), or if a latent is not a continuous latent.
    pub fn new(model: &'m Model, latents: &[NodeId], state: &State) -> Option<Self> {
        let graph = model.graph();
        let n = graph.len();
        if model
            .observed()
            .iter()
            .any(|&id| !graph[id].is_probabilistic())
        {
            return None;
        }
        let mut dynamic = vec![false; n];
        for &id in latents {
            let node = graph.node(id)?;
            if !node.is_probabilistic() || node.dtype != DType::F64 || state.is_observed(id) {
                return None;
            }
            dynamic[id.0] = true;
        }
        // as the cascade: deterministic, unobserved descendants (ids are a topological order); and, as the
        // general path computes a deterministic node without a value when it is needed, those too
        // (once, here, if it is computed from constants alone)
        let mut folded: Vec<Option<Value>> = vec![None; n];
        for id in graph.ids() {
            let node = &graph[id];
            if !dynamic[id.0] && !node.is_probabilistic() && !state.is_observed(id) {
                let missing = state.value(id).is_none();
                dynamic[id.0] = node.parents.iter().any(|p| dynamic[p.0]);
                if missing && !dynamic[id.0] {
                    folded[id.0] = fold(graph, id, &folded);
                    dynamic[id.0] = folded[id.0].is_none();
                }
            }
        }
        let differentiable = |id: NodeId| dynamic[id.0] && is_differentiable(graph, id);
        let mut latent_index = vec![NONE; n];
        for (i, id) in latents.iter().enumerate() {
            latent_index[id.0] = i;
        }
        let mut compiled = Self {
            model,
            latents: latents.to_vec(),
            offsets: vec![NONE; n],
            lens: graph
                .ids()
                .map(|id| graph[id].shape.iter().product())
                .collect(),
            wanted: graph.ids().map(differentiable).collect(),
            seeded: graph
                .ids()
                .map(|id| {
                    dynamic[id.0]
                        && graph[id].dtype == DType::F64
                        && !matches!(graph[id].op, Op::Constant(_))
                })
                .collect(),
            latent_index,
            dynamic,
            folded,
            items: Vec::new(),
            kernels: Vec::new(),
            kernel_parents: Vec::new(),
            terms: Vec::new(),
            loads: Vec::new(),
            first_dynamic: 0,
            registers: Vec::new(),
            adjoints: Vec::new(),
            touched: vec![false; n],
            values: vec![None; n],
            scratch: Vec::new(),
            parts: Vec::new(),
            traces: Vec::new(),
            direct: Vec::new(),
            has_direct: vec![false; latents.len()],
            gradient: Vec::new(),
            has_gradient: vec![false; latents.len()],
        };
        // the kernels and terms, and which of the nodes that don't depend on the latents they read
        let mut read = vec![false; n];
        let mut temporaries = vec![0; n];
        for id in graph.ids() {
            let node = &graph[id];
            if !compiled.dynamic[id.0] || node.is_probabilistic() {
                continue;
            }
            match compiled.compile_node(graph, id) {
                Some(kernel) => {
                    for &p in &node.parents {
                        read[p.0] |= graph[p].dtype == DType::F64;
                    }
                    temporaries[id.0] = kernel.temporaries(compiled.lens[id.0]);
                    compiled.kernels.push(kernel);
                    compiled.items.push(Item::Compiled {
                        node: id,
                        kernel: compiled.kernels.len() - 1,
                    });
                }
                None => compiled.items.push(Item::General { node: id }),
            }
        }
        for &node in model.probabilistic_joint() {
            let term = match RegisterTerm::compile(graph, node, &compiled.dynamic) {
                Some(term) => {
                    for p in std::iter::once(node).chain(graph[node].parents.iter().copied()) {
                        read[p.0] |= graph[p].dtype == DType::F64;
                    }
                    Term::Registers(term)
                }
                None => Term::General(node),
            };
            compiled.terms.push(term);
        }
        // the registers: the nodes that don't depend on the latents, then those that do, each after its parents
        // and any temporaries of its kernel
        let mut registers = 0;
        for id in graph.ids() {
            if read[id.0] && !compiled.dynamic[id.0] {
                compiled.offsets[id.0] = registers;
                registers += compiled.lens[id.0];
                if constant(graph, id, &compiled.folded).is_none() {
                    compiled.loads.push(id);
                }
            }
        }
        compiled.first_dynamic = registers;
        for id in graph.ids() {
            if compiled.dynamic[id.0] && graph[id].dtype == DType::F64 {
                compiled.offsets[id.0] = registers + temporaries[id.0];
                registers += temporaries[id.0] + compiled.lens[id.0];
            }
        }
        compiled.resolve_registers(graph);
        compiled.plan_reverse(graph);
        compiled.traces = vec![Vec::new(); compiled.kernels.len()];
        compiled.registers = vec![0.0; registers];
        compiled.adjoints = vec![0.0; registers];
        compiled.direct = vec![0.0; registers];
        compiled.gradient = vec![0.0; registers];
        for id in graph.ids() {
            let at = compiled.offsets[id.0];
            if at == NONE || compiled.dynamic[id.0] {
                continue;
            }
            if let Some(Value::F64(t)) = constant(graph, id, &compiled.folded) {
                compiled.registers[at..at + t.len()].copy_from_slice(t.as_slice());
            }
        }
        Some(compiled)
    }

    /// The latents the gradient is with respect to.
    pub fn latents(&self) -> &[NodeId] {
        &self.latents
    }

    /// The kernel computing a dependent deterministic node, with its operands' registers left to
    /// [`resolve_registers`](Self::resolve_registers); None if its op is not compiled.
    fn compile_node(&self, graph: &Graph, id: NodeId) -> Option<Kernel> {
        let node = &graph[id];
        if node.dtype != DType::F64 {
            return None;
        }
        let parents = &node.parents;
        let operand = |p: NodeId| Operand::new(graph[p].shape(), node.shape());
        let f64_parent = |p: NodeId| graph[p].dtype == DType::F64;
        Some(match &node.op {
            Op::Unary(op) => {
                if matches!(
                    op,
                    UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Sign
                ) || parents.len() != 1
                    || !f64_parent(parents[0])
                    || graph[parents[0]].shape() != node.shape()
                {
                    return None;
                }
                Kernel::Unary { op: *op, x: NONE }
            }
            Op::Binary(op) => {
                // the ops whose element derivatives are formed exactly as the tensor rules form them
                if !matches!(
                    op,
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Pow
                ) || parents.len() != 2
                    || !parents.iter().all(|&p| f64_parent(p))
                {
                    return None;
                }
                Kernel::Binary {
                    op: *op,
                    l: operand(parents[0])?,
                    r: operand(parents[1])?,
                }
            }
            Op::Gather { axis } => {
                // along constant indices only: which element goes where is then fixed
                let [x, indices] = parents[..] else {
                    return None;
                };
                if !f64_parent(x) {
                    return None;
                }
                let Op::Constant(Value::I64(indices)) = &graph[indices].op else {
                    return None;
                };
                let numbers = DoubleTensor::new(
                    graph[x].shape(),
                    (0..self.lens[x.0]).map(|i| i as f64).collect(),
                )
                .ok()?;
                let moved = eval(
                    &Op::Gather { axis: *axis },
                    &[&Value::F64(numbers), &Value::I64(indices.clone())],
                )
                .ok()?;
                copies(&moved, node.shape(), &[0])?
            }
            // over dimensions of one element: nothing is summed
            Op::Reduce {
                kind: ReduceOp::Sum,
                ..
            } if parents.len() == 1
                && f64_parent(parents[0])
                && self.lens[parents[0].0] == self.lens[id.0]
                && self.lens[id.0] > 0 =>
            {
                Kernel::Identity { x: NONE }
            }
            Op::Scan(body) => {
                if !parents.iter().all(|&p| f64_parent(p)) {
                    return None;
                }
                Kernel::Scan {
                    program: body.program()?,
                    parents: vec![NONE; parents.len()],
                }
            }
            Op::Proxy
            | Op::Take(_)
            | Op::Stack(_)
            | Op::Concat(_)
            | Op::Slice(_)
            | Op::Reshape(_)
            | Op::Permute(_)
            | Op::Transpose
            | Op::Broadcast(_) => {
                if parents.is_empty() || !parents.iter().all(|&p| f64_parent(p)) {
                    return None;
                }
                // each parent's elements numbered after the previous parents', so that the moved numbers say both
                // which parent and which element
                let mut first = Vec::with_capacity(parents.len());
                let mut total = 0;
                let numbered: Vec<Value> = parents
                    .iter()
                    .map(|&p| {
                        first.push(total);
                        let t = DoubleTensor::new(
                            graph[p].shape(),
                            (total..total + self.lens[p.0]).map(|i| i as f64).collect(),
                        );
                        total += self.lens[p.0];
                        t.map(Value::F64)
                    })
                    .collect::<std::result::Result<_, _>>()
                    .ok()?;
                let moved = match &node.op {
                    Op::Proxy => numbered[0].clone(),
                    op => eval(op, &numbered.iter().collect::<Vec<_>>()).ok()?,
                };
                copies(&moved, node.shape(), &first)?
            }
            _ => return None,
        })
    }

    /// Fills in every kernel's (and register term's) operand registers from its parents' offsets.
    fn resolve_registers(&mut self, graph: &Graph) {
        let offsets = &self.offsets;
        for term in &mut self.terms {
            if let Term::Registers(term) = term {
                term.resolve(graph, offsets);
            }
        }
        for item in &self.items {
            let Item::Compiled { node, kernel } = item else {
                continue;
            };
            let parents = &graph[*node].parents;
            match &mut self.kernels[*kernel] {
                Kernel::Unary { x, .. } | Kernel::Identity { x } => *x = offsets[parents[0].0],
                Kernel::Binary { l, r, .. } => {
                    let mut temporary = offsets[node.0];
                    for (operand, p) in [(l, parents[0]), (r, parents[1])] {
                        operand.resolve(offsets[p.0]);
                        if let Operand::Broadcast(b) = operand {
                            temporary -= self.lens[node.0];
                            b.temporary = temporary;
                        }
                    }
                }
                Kernel::Copy { from, sources } => {
                    for (f, &(parent, element)) in from.iter_mut().zip(sources.iter()) {
                        *f = offsets[parents[parent].0] + element;
                    }
                }
                Kernel::Scan { parents: at, .. } => {
                    for (at, p) in at.iter_mut().zip(parents) {
                        *at = offsets[p.0];
                    }
                }
            }
        }
    }

    /// Plans which of each kernel's parents take a cotangent from it.
    fn plan_reverse(&mut self, graph: &Graph) {
        for item in &self.items {
            let Item::Compiled { node, kernel } = item else {
                continue;
            };
            let reaches = |j: usize| match &self.kernels[*kernel] {
                Kernel::Scan { program, .. } => self.lens[node.0] > 0 && program.reaches(j),
                _ => true,
            };
            let parents = graph[*node].parents.iter().enumerate();
            let parents = parents.map(|(j, p)| Parent {
                at: self.offsets[p.0],
                len: self.lens[p.0],
                wanted: self.wanted[p.0] && self.offsets[p.0] != NONE && reaches(j),
                touched: false,
            });
            self.kernel_parents.push(parents.collect());
        }
    }

    /// The joint log probability at the latents' constrained values `values` (one tensor per latent, in order),
    /// each node's term weighted by `weights`, and unless it is impossible (−∞), its gradient with respect to each
    /// latent (in order; None where it doesn't depend on it). Every other value is read from `state`, which isn't
    /// changed.
    pub(crate) fn log_prob_and_gradient(
        &mut self,
        values: &[DoubleTensor],
        state: &State,
        weights: Weights<'_>,
    ) -> Result<(f64, Option<Vec<Option<DoubleTensor>>>)> {
        self.load_latents(values)?;
        let Some(log_prob) = self.evaluate_loaded(state, weights)? else {
            return Ok((f64::NEG_INFINITY, None));
        };
        let graph = self.model.graph();
        let gradient = (0..self.latents.len())
            .map(|i| {
                self.latent_gradient(i)
                    .map(|g| DoubleTensor::new(graph[self.latents[i]].shape(), g.to_vec()))
                    .transpose()
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok((log_prob, Some(gradient)))
    }

    /// The registers holding latent `i`'s (constrained) value, for the caller to fill in before
    /// [`evaluate_loaded`](Self::evaluate_loaded).
    pub(crate) fn latent_registers(&mut self, i: usize) -> &mut [f64] {
        let id = self.latents[i];
        let at = self.offsets[id.0];
        &mut self.registers[at..at + self.lens[id.0]]
    }

    /// The gradient with respect to latent `i` from the last [`evaluate_loaded`](Self::evaluate_loaded), or None
    /// where the log probability doesn't depend on it.
    pub(crate) fn latent_gradient(&self, i: usize) -> Option<&[f64]> {
        let id = self.latents[i];
        let at = self.offsets[id.0];
        self.has_gradient[i].then(|| &self.gradient[at..at + self.lens[id.0]])
    }

    /// The joint log probability at the latents' values in their registers (with each latent's gradient left for
    /// [`latent_gradient`](Self::latent_gradient)), or None where it is impossible (−∞, including where evaluating
    /// the model fails at an impossible point).
    pub(crate) fn evaluate_loaded(
        &mut self,
        state: &State,
        weights: Weights<'_>,
    ) -> Result<Option<f64>> {
        match self.evaluate(state, weights) {
            Err(e) if e.is_impossible_point() => Ok(None),
            Ok(Some(log_prob)) if log_prob.is_finite() => Ok(Some(log_prob)),
            Ok(_) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Copies the latents' values into their registers.
    fn load_latents(&mut self, values: &[DoubleTensor]) -> Result<()> {
        let graph = self.model.graph();
        if values.len() != self.latents.len() {
            return Err(GraphError::InvalidValue(format!(
                "expected {} latent values, got {}",
                self.latents.len(),
                values.len()
            )));
        }
        for (&id, value) in self.latents.iter().zip(values) {
            if value.shape() != graph[id].shape() {
                return Err(GraphError::InvalidValue(format!(
                    "{} has shape {:?}, not {:?}",
                    graph.describe(id),
                    graph[id].shape(),
                    value.shape()
                )));
            }
            let at = self.offsets[id.0];
            self.registers[at..at + value.len()].copy_from_slice(value.as_slice());
        }
        Ok(())
    }

    fn evaluate(&mut self, state: &State, weights: Weights<'_>) -> Result<Option<f64>> {
        let model = self.model;
        let graph = model.graph();
        // the forward pass
        for v in &mut self.values {
            *v = None;
        }
        for &id in &self.loads {
            let value = static_f64(state, id)?;
            let at = self.offsets[id.0];
            self.registers[at..at + value.len()].copy_from_slice(value.as_slice());
        }
        for i in 0..self.items.len() {
            match self.items[i].clone() {
                Item::Compiled { node, kernel } => {
                    let (out, len) = (self.offsets[node.0], self.lens[node.0]);
                    self.kernels[kernel].forward(
                        &mut self.registers,
                        out,
                        len,
                        &mut self.traces[kernel],
                    );
                }
                Item::General { node } => {
                    self.materialize_parents(graph, node)?;
                    let value = {
                        let parents = self.parent_values(graph, state, node)?;
                        match &graph[node].op {
                            Op::Proxy if parents.is_empty() => {
                                return Err(GraphError::Proxy(format!(
                                    "proxy node {node:?} was never connected"
                                )));
                            }
                            op => eval(op, &parents)?,
                        }
                    };
                    if let (Value::F64(t), true) = (&value, self.offsets[node.0] != NONE) {
                        let at = self.offsets[node.0];
                        self.registers[at..at + t.len()].copy_from_slice(t.as_slice());
                    }
                    self.values[node.0] = Some(value);
                }
            }
        }

        // the terms, in order, with their gradient parts seeded into the cotangents
        self.adjoints[self.first_dynamic..].fill(0.0);
        self.touched.fill(false);
        let mut log_prob = 0.0;
        self.has_direct.fill(false);
        for t in 0..self.terms.len() {
            let term = match &self.terms[t] {
                Term::General(node) => self.general_term(graph, state, weights, *node)?,
                Term::Registers(_) => self.register_term(graph, state, weights, t)?,
            };
            match term {
                Some(term) => log_prob += term,
                None => return Ok(None),
            }
        }

        // the reverse pass, from the last dependent node to the first
        for i in (0..self.items.len()).rev() {
            match self.items[i].clone() {
                Item::Compiled { node, kernel } => {
                    self.reverse_compiled(graph, node, kernel);
                }
                Item::General { node } => self.reverse_general(graph, state, node)?,
            }
        }

        // each latent's gradient: its own term's derivative, then the cotangent from the rest
        for i in 0..self.latents.len() {
            let id = self.latents[i];
            let range = self.offsets[id.0]..self.offsets[id.0] + self.lens[id.0];
            let (direct, swept) = (self.has_direct[i], self.touched[id.0]);
            self.has_gradient[i] = direct || swept;
            let gradient = &mut self.gradient[range.clone()];
            match (direct, swept) {
                (true, true) => {
                    for ((g, d), s) in gradient
                        .iter_mut()
                        .zip(&self.direct[range.clone()])
                        .zip(&self.adjoints[range])
                    {
                        *g = d + s;
                    }
                }
                (true, false) => gradient.copy_from_slice(&self.direct[range]),
                (false, true) => gradient.copy_from_slice(&self.adjoints[range]),
                (false, false) => {}
            }
        }
        Ok(Some(log_prob))
    }

    /// A term by its distribution's general code: its weighted value (None if it is impossible), with its gradient
    /// parts seeded into the cotangents.
    fn general_term(
        &mut self,
        graph: &Graph,
        state: &State,
        weights: Weights<'_>,
        node: NodeId,
    ) -> Result<Option<f64>> {
        self.materialize(graph, node)?;
        self.materialize_parents(graph, node)?;
        let (term, parts) = {
            let value = self.value_of(graph, state, node)?;
            let parents = self.parent_values(graph, state, node)?;
            term_and_parts(graph, node, value, &parents)?
        };
        if !term.is_finite() {
            return Ok(None);
        }
        let w = weight_of(weights, node);
        let Some(parts) = parts else {
            return Ok(Some(weighted_term(w, term)));
        };
        let (value_gradient, parameters) = scale_parts(parts, w);
        let i = self.latent_index[node.0];
        if let Some(dx) = value_gradient.filter(|_| i != NONE) {
            let at = self.offsets[node.0];
            self.direct[at..at + dx.len()].copy_from_slice(dx.as_slice());
            self.has_direct[i] = true;
        }
        for (&parent, dp) in graph[node].parents.iter().zip(parameters) {
            let Some(dp) = dp else { continue };
            if !self.seeded[parent.0] {
                continue;
            }
            let seed = sum_to_shape(dp, graph[parent].shape())?;
            self.accumulate(parent, seed.as_slice());
        }
        Ok(Some(weighted_term(w, term)))
    }

    /// A term from the registers: the weighted value (None if impossible), with the gradient parts seeded.
    fn register_term(
        &mut self,
        graph: &Graph,
        state: &State,
        weights: Weights<'_>,
        t: usize,
    ) -> Result<Option<f64>> {
        let Term::Registers(term) = &self.terms[t] else {
            unreachable!("a register term")
        };
        let node = term.node;
        let latent = self.latent_index[node.0];
        let parents = &graph[node].parents;
        let w = weight_of(weights, node);
        let total = term.evaluate(
            &self.registers,
            state,
            (self.offsets[node.0], self.lens[node.0]),
            latent != NONE,
            |j| self.seeded[parents[j].0],
            w,
            &mut self.parts,
        )?;
        if !total.is_finite() {
            return Ok(None);
        }
        let mut direct = None;
        if latent != NONE {
            let at = self.offsets[node.0];
            direct = Some(&mut self.direct[at..at + self.lens[node.0]]);
            self.has_direct[latent] = true;
        }
        let (adjoints, touched) = (&mut self.adjoints, &mut self.touched);
        let (seeded, offsets, lens) = (&self.seeded, &self.offsets, &self.lens);
        term.seed(
            &self.parts,
            lens[node.0],
            direct,
            &mut self.scratch,
            |j, contribution| {
                let p = parents[j];
                if seeded[p.0] {
                    let at = offsets[p.0];
                    accumulate(
                        &mut adjoints[at..at + lens[p.0]],
                        &mut touched[p.0],
                        contribution,
                    );
                }
            },
        );
        Ok(Some(weighted_term(w, total)))
    }

    /// Adds a contribution to a dependent f64 node's cotangent (or sets it, if it has none yet).
    fn accumulate(&mut self, node: NodeId, contribution: &[f64]) {
        let at = self.offsets[node.0];
        accumulate(
            &mut self.adjoints[at..at + contribution.len()],
            &mut self.touched[node.0],
            contribution,
        );
    }

    /// The reverse rule of a compiled node.
    fn reverse_compiled(&mut self, graph: &Graph, node: NodeId, kernel: usize) {
        if !self.touched[node.0] {
            return;
        }
        let ids = &graph[node].parents;
        let parents = &mut self.kernel_parents[kernel];
        for (parent, p) in parents.iter_mut().zip(ids) {
            parent.touched = self.touched[p.0];
        }
        self.kernels[kernel].reverse(
            &self.registers,
            &mut self.adjoints,
            self.offsets[node.0],
            self.lens[node.0],
            parents,
            &self.traces[kernel],
            &mut self.scratch,
        );
        for (parent, p) in parents.iter().zip(ids) {
            self.touched[p.0] |= parent.wanted;
        }
    }

    /// The reverse rule of a node computed by its general rules, as the general sweep applies it.
    fn reverse_general(&mut self, graph: &Graph, state: &State, node: NodeId) -> Result<()> {
        if !self.touched[node.0] || self.offsets[node.0] == NONE || !is_differentiable(graph, node)
        {
            return Ok(());
        }
        let node_ref = &graph[node];
        let at = self.offsets[node.0];
        let cotangent = DoubleTensor::new(
            &crate::autodiff::batched_shape(1, node_ref.shape()),
            self.adjoints[at..at + self.lens[node.0]].to_vec(),
        )?;
        self.materialize_parents(graph, node)?;
        let contributions: Vec<Option<DoubleTensor>> = {
            let out = self.value_of(graph, state, node)?;
            if masked_out(&cotangent, out) {
                node_ref
                    .parents
                    .iter()
                    .map(|&p| Some(DoubleTensor::zeros(graph[p].shape())))
                    .collect()
            } else {
                let parents = self.parent_values(graph, state, node)?;
                match scalar_vjp(node_ref, &parents, out, &cotangent) {
                    Some(fast) => fast.into_iter().collect(),
                    None => vjp(graph, node, &parents, out, cotangent, 1)?,
                }
            }
        };
        for (&p, c) in node_ref.parents.iter().zip(contributions) {
            let Some(c) = c else { continue };
            if self.wanted[p.0] && self.offsets[p.0] != NONE {
                self.accumulate(p, c.as_slice());
            }
        }
        Ok(())
    }

    /// Makes a dependent f64 node's value a tensor from its registers, if it isn't one already.
    fn materialize(&mut self, graph: &Graph, node: NodeId) -> Result<()> {
        if self.dynamic[node.0] && self.values[node.0].is_none() && self.offsets[node.0] != NONE {
            let at = self.offsets[node.0];
            self.values[node.0] = Some(Value::F64(DoubleTensor::new(
                graph[node].shape(),
                self.registers[at..at + self.lens[node.0]].to_vec(),
            )?));
        }
        Ok(())
    }

    fn materialize_parents(&mut self, graph: &Graph, node: NodeId) -> Result<()> {
        for &p in &graph[node].parents {
            self.materialize(graph, p)?;
        }
        Ok(())
    }

    /// A node's value: its tensor if it depends on the latents (made by [`materialize`](Self::materialize) or
    /// by its general rules), else its value in the state.
    fn value_of<'a>(&'a self, graph: &Graph, state: &'a State, node: NodeId) -> Result<&'a Value> {
        if self.dynamic[node.0] {
            self.values[node.0].as_ref().ok_or_else(|| {
                GraphError::InvalidValue(format!("{} has no value", graph.describe(node)))
            })
        } else {
            self.folded[node.0]
                .as_ref()
                .or_else(|| state.value(node))
                .ok_or(GraphError::MissingValue(node))
        }
    }

    fn parent_values<'a>(
        &'a self,
        graph: &Graph,
        state: &'a State,
        node: NodeId,
    ) -> Result<smallvec::SmallVec<[&'a Value; 4]>> {
        graph[node]
            .parents
            .iter()
            .map(|&p| self.value_of(graph, state, p))
            .collect()
    }
}

/// The copy kernel taking a moved tensor of element numbers to a node's elements: element k of the node is number
/// `moved[k]`, where each parent's numbers start at its entry of `first`.
fn copies(moved: &Value, shape: &[usize], first: &[usize]) -> Option<Kernel> {
    let Value::F64(moved) = moved else {
        return None;
    };
    if moved.shape() != shape {
        return None;
    }
    let sources: Vec<(usize, usize)> = moved
        .as_slice()
        .iter()
        .map(|&number| {
            let number = number as usize;
            let parent = first.iter().rposition(|&f| f <= number).unwrap_or(0);
            (parent, number - first[parent])
        })
        .collect();
    if first.len() == 1 && sources.iter().enumerate().all(|(k, s)| s.1 == k) {
        // the whole parent in order (a parent with more elements is read as a prefix)
        return Some(Kernel::Identity { x: NONE });
    }
    Some(Kernel::Copy {
        from: vec![NONE; sources.len()],
        sources,
    })
}

/// Adds a contribution to a cotangent (or sets it, if it has none yet).
fn accumulate(slot: &mut [f64], touched: &mut bool, contribution: &[f64]) {
    if std::mem::replace(touched, true) {
        kernel::add(slot, contribution);
    } else {
        slot.copy_from_slice(contribution);
    }
}

/// The value of a constant node, or of one computed from constants (in `folded`).
fn constant<'a>(graph: &'a Graph, id: NodeId, folded: &'a [Option<Value>]) -> Option<&'a Value> {
    match &graph[id].op {
        Op::Constant(value) => Some(value),
        _ => folded[id.0].as_ref(),
    }
}

/// The value of a deterministic node whose parents are constants or computed from constants; None if it has other
/// parents, or none, or can't be computed.
fn fold(graph: &Graph, id: NodeId, folded: &[Option<Value>]) -> Option<Value> {
    let node = &graph[id];
    if node.parents.is_empty() || node.is_factor() {
        return None;
    }
    let parents = node
        .parents
        .iter()
        .map(|&p| constant(graph, p, folded))
        .collect::<Option<Vec<_>>>()?;
    match &node.op {
        Op::Proxy => Some(parents[0].clone()),
        op => eval(op, &parents).ok(),
    }
}

/// The value in the state of a node that doesn't depend on the latents, as f64.
fn static_f64(state: &State, id: NodeId) -> Result<&DoubleTensor> {
    state
        .value(id)
        .ok_or(GraphError::MissingValue(id))?
        .as_f64()
        .ok_or_else(|| GraphError::InvalidValue(format!("node {id:?} is not f64")))
}

/// The gradient as a [`LogProbGradient`], for the parameterisation's pull back.
pub(crate) fn as_log_prob_gradient(
    latents: &[NodeId],
    gradient: Vec<Option<DoubleTensor>>,
    nodes: usize,
) -> Result<LogProbGradient> {
    let mut result = LogProbGradient::with_capacity(nodes);
    for (&id, g) in latents.iter().zip(gradient) {
        if let Some(g) = g {
            result.add(id, g)?;
        }
    }
    Ok(result)
}
