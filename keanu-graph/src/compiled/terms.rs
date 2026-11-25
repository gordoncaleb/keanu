//! The terms of a [`CompiledModel`](super::CompiledModel) computed from its registers, exactly as their families'
//! code computes them.

use super::kernel::{NONE, Operand};
use crate::error::{GraphError, Result};
use crate::graph::{Graph, NodeId};
use crate::op::mixture::{invalid_weight_row, log_sum_exp, scale_derivative, weighted_log_term};
use crate::op::{DistributionKind, Op};
use crate::state::State;
use crate::value::{DType, Value};
use keanu_distributions::{
    BernoulliLogit, Gaussian, HalfCauchy, HalfGaussian, LocationScaleStudentT, LogNormal,
};

/// A probabilistic node's term, computed from the registers.
#[derive(Clone, Debug)]
pub(super) struct RegisterTerm {
    pub(super) node: NodeId,
    family: Family,
    /// The parameters, in order. An element-wise family's are broadcast to the node's shape.
    parameters: Vec<Operand>,
}

/// The families whose terms are computed from the registers.
#[derive(Clone, Copy, Debug)]
enum Family {
    /// Element-wise.
    Gaussian,
    /// Element-wise: a location-scale Student-t.
    StudentT,
    /// Element-wise, usually of one element: the scales' priors.
    HalfGaussian,
    HalfCauchy,
    LogNormal,
    /// Element-wise: a Bernoulli by its log odds, its values read from the state.
    BernoulliLogit,
    /// A mixture of this many Gaussians, with one mean, scale and weight each shared by every element.
    GaussianMixture(usize),
}

impl RegisterTerm {
    /// A node's term, with its operands' registers left to [`resolve`](Self::resolve); None if it isn't of one of
    /// the families, or its value and parameters don't have the types and shapes they take.
    pub(super) fn compile(graph: &Graph, node: NodeId, dynamic: &[bool]) -> Option<Self> {
        let n = &graph[node];
        let Op::Distribution(distribution) = &n.op else {
            return None;
        };
        let (family, arity, dtype) = match &distribution.kind {
            DistributionKind::Gaussian => (Family::Gaussian, 2, DType::F64),
            DistributionKind::LocationScaleStudentT => (Family::StudentT, 3, DType::F64),
            DistributionKind::HalfGaussian => (Family::HalfGaussian, 1, DType::F64),
            DistributionKind::HalfCauchy => (Family::HalfCauchy, 1, DType::F64),
            DistributionKind::LogNormal => (Family::LogNormal, 2, DType::F64),
            DistributionKind::BernoulliLogit if !dynamic[node.0] => {
                (Family::BernoulliLogit, 1, DType::Bool)
            }
            DistributionKind::Mixture(component)
                if matches!(**component, DistributionKind::Gaussian) =>
            {
                let &[count] = graph[*n.parents.last()?].shape() else {
                    return None;
                };
                (Family::GaussianMixture(count), 3, DType::F64)
            }
            _ => return None,
        };
        if n.dtype != dtype
            || n.parents.len() != arity
            || !n.parents.iter().all(|&p| graph[p].dtype == DType::F64)
        {
            return None;
        }
        let parameters = match family {
            Family::GaussianMixture(count) => {
                if count < 2 || n.parents.iter().any(|&p| graph[p].shape() != [count]) {
                    return None;
                }
                vec![Operand::Same(NONE); arity]
            }
            _ => n
                .parents
                .iter()
                .map(|&p| Operand::new(graph[p].shape(), n.shape()))
                .collect::<Option<_>>()?,
        };
        Some(Self {
            node,
            family,
            parameters,
        })
    }

    /// Fills in the parameters' registers.
    pub(super) fn resolve(&mut self, graph: &Graph, offsets: &[usize]) {
        for (operand, p) in self.parameters.iter_mut().zip(&graph[self.node].parents) {
            operand.resolve(offsets[p.0]);
        }
    }

    /// The term's value, unweighted, with its gradient parts times `w` left in `parts` for [`seed`](Self::seed):
    /// the one with respect to the value if `wants_value`, and with respect to the parameters that `wants` (the
    /// others' are unspecified). The value's `len` elements start at register `at` (or are read from the state, if
    /// it isn't f64).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate(
        &self,
        registers: &[f64],
        state: &State,
        (at, len): (usize, usize),
        wants_value: bool,
        wants: impl Fn(usize) -> bool,
        w: f64,
        parts: &mut Vec<f64>,
    ) -> Result<f64> {
        if let Family::GaussianMixture(count) = self.family {
            let x = &registers[at..at + len];
            return Ok(self.gaussian_mixture(registers, x, count, wants_value, w, parts));
        }
        parts.clear();
        parts.resize((1 + self.parameters.len()) * len, 0.0);
        let total = match self.family {
            Family::Gaussian => {
                let x = &registers[at..at + len];
                let wanted = [wants_value, wants(0), wants(1)];
                self.gaussian(registers, x, wanted, parts)
            }
            Family::StudentT => self.student_t(registers, &registers[at..at + len], parts),
            Family::HalfGaussian => self.each(registers, at, len, parts, |x, [sigma]| {
                HalfGaussian::element_log_prob_and_gradient(x, sigma)
            }),
            Family::HalfCauchy => self.each(registers, at, len, parts, |x, [scale]| {
                HalfCauchy::element_log_prob_and_gradient(x, scale)
            }),
            Family::LogNormal => self.each(registers, at, len, parts, |x, [mu, sigma]| {
                LogNormal::element_log_prob_and_gradient(x, mu, sigma)
            }),
            Family::BernoulliLogit => {
                let Some(Value::Bool(x)) = state.value(self.node) else {
                    return Err(GraphError::MissingValue(self.node));
                };
                let logit = &self.parameters[0];
                let mut total = 0.0;
                for (k, (&x, part)) in x.as_slice().iter().zip(&mut parts[len..]).enumerate() {
                    let eta = registers[logit.register(k)];
                    let (lp, d) = BernoulliLogit::element_log_prob_and_gradient(x, eta);
                    total += lp;
                    *part = d;
                }
                total
            }
            Family::GaussianMixture(_) => unreachable!("handled above"),
        };
        if w != 1.0 {
            for p in parts {
                *p *= w;
            }
        }
        Ok(total)
    }

    /// The parts' seeds: the value's is written to `direct`, and each parameter's, summed over the elements it was
    /// broadcast to, is given to `seed` (with its index, in order).
    pub(super) fn seed(
        &self,
        parts: &[f64],
        len: usize,
        direct: Option<&mut [f64]>,
        scratch: &mut Vec<f64>,
        mut seed: impl FnMut(usize, &[f64]),
    ) {
        let (value, mut rest) = parts.split_at(len);
        if let Some(direct) = direct {
            direct.copy_from_slice(value);
        }
        let width = match self.family {
            Family::GaussianMixture(count) => count,
            _ => len,
        };
        for (j, operand) in self.parameters.iter().enumerate() {
            let part;
            (part, rest) = rest.split_at(width);
            match operand {
                Operand::Same(_) => seed(j, part),
                Operand::Scalar(_) => seed(j, &[part.iter().fold(0.0, |total, p| total + p)]),
                Operand::Broadcast(b) => {
                    scratch.clear();
                    scratch.resize(b.parent_len, 0.0);
                    b.reduce(part, scratch);
                    seed(j, scratch);
                }
            }
        }
    }

    /// The terms' sum and every part of an element-wise family, by the function of one element.
    #[inline(always)]
    fn each<const P: usize, const N: usize>(
        &self,
        registers: &[f64],
        at: usize,
        len: usize,
        parts: &mut [f64],
        f: impl Fn(f64, [f64; P]) -> (f64, [f64; N]),
    ) -> f64 {
        let mut total = 0.0;
        for k in 0..len {
            let p = std::array::from_fn(|j| registers[self.parameters[j].register(k)]);
            let (lp, d) = f(registers[at + k], p);
            total += lp;
            for (j, d) in d.into_iter().enumerate() {
                parts[j * len + k] = d;
            }
        }
        total
    }

    fn gaussian(
        &self,
        registers: &[f64],
        x: &[f64],
        [wants_x, wants_mu, wants_sigma]: [bool; 3],
        parts: &mut [f64],
    ) -> f64 {
        let len = x.len();
        let [mu, sigma] = &self.parameters[..] else {
            unreachable!("a Gaussian's parameters")
        };
        let element = Gaussian::element_log_prob_and_gradient;
        let (dx, rest) = parts.split_at_mut(len);
        let (dm, ds) = rest.split_at_mut(len);
        // a loop per part, for each kind of parameter, so that they can be vectorised; the log densities are formed
        // in ds and summed in order
        macro_rules! loops {
            ($m:expr, $s:expr, $ln:expr) => {{
                for k in 0..len {
                    ds[k] = element(x[k], $m(k), $s(k), $ln(k, ds[k])).0;
                }
                let total = ds.iter().fold(0.0, |total, lp| total + lp);
                if wants_x {
                    for k in 0..len {
                        dx[k] = element(x[k], $m(k), $s(k), 0.0).1[0];
                    }
                }
                if wants_mu {
                    for k in 0..len {
                        dm[k] = element(x[k], $m(k), $s(k), 0.0).1[1];
                    }
                }
                if wants_sigma {
                    for k in 0..len {
                        ds[k] = element(x[k], $m(k), $s(k), 0.0).1[2];
                    }
                }
                total
            }};
        }
        match sigma {
            // one scale has its logarithm taken once
            Operand::Scalar(s) => {
                let s = registers[*s];
                let ln = s.ln();
                match mu {
                    Operand::Same(m) => {
                        let m = &registers[*m..*m + len];
                        loops!(|k: usize| m[k], |_| s, |_, _| ln)
                    }
                    Operand::Scalar(m) => {
                        let m = registers[*m];
                        loops!(|_| m, |_| s, |_, _| ln)
                    }
                    mu => loops!(|k| registers[mu.register(k)], |_| s, |_, _| ln),
                }
            }
            sigma => {
                for (k, ln) in ds.iter_mut().enumerate() {
                    *ln = registers[sigma.register(k)].ln();
                }
                match (mu, sigma) {
                    (Operand::Same(m), Operand::Same(s)) => {
                        let (m, s) = (&registers[*m..*m + len], &registers[*s..*s + len]);
                        loops!(|k: usize| m[k], |k: usize| s[k], |_, ln| ln)
                    }
                    (Operand::Scalar(m), Operand::Same(s)) => {
                        let (m, s) = (registers[*m], &registers[*s..*s + len]);
                        loops!(|_| m, |k: usize| s[k], |_, ln| ln)
                    }
                    (mu, sigma) => loops!(
                        |k| registers[mu.register(k)],
                        |k| registers[sigma.register(k)],
                        |_, ln| ln
                    ),
                }
            }
        }
    }

    fn student_t(&self, registers: &[f64], x: &[f64], parts: &mut [f64]) -> f64 {
        use LocationScaleStudentT as T;
        let len = x.len();
        let [nu, mu, sigma] = &self.parameters[..] else {
            unreachable!("a Student-t's parameters")
        };
        // with one nu and one sigma, the parts that depend only on them are computed once
        let common = match (nu, sigma) {
            (Operand::Scalar(nu), Operand::Scalar(sigma)) => {
                Some(T::element_common(registers[*nu], registers[*sigma]))
            }
            _ => None,
        };
        let mut total = 0.0;
        for (k, &x) in x.iter().enumerate() {
            let m = registers[mu.register(k)];
            let (lp, [dx, dn, dm, ds]) = match &common {
                Some(common) => T::element_log_prob_and_gradient_with(x, m, common),
                None => T::element_log_prob_and_gradient(
                    x,
                    registers[nu.register(k)],
                    m,
                    registers[sigma.register(k)],
                ),
            };
            total += lp;
            parts[k] = dx;
            parts[len + k] = dn;
            parts[2 * len + k] = dm;
            parts[3 * len + k] = ds;
        }
        total
    }

    /// A Gaussian mixture's term: as the mixture's `log_prob`, with the logarithms of the scales and weights taken
    /// once. The parameters' parts are summed over the elements.
    fn gaussian_mixture(
        &self,
        registers: &[f64],
        x: &[f64],
        count: usize,
        wants_value: bool,
        w: f64,
        parts: &mut Vec<f64>,
    ) -> f64 {
        let parameter = |j: usize| match &self.parameters[j] {
            Operand::Same(at) => &registers[*at..*at + count],
            _ => unreachable!("a mixture's parameter"),
        };
        let (mu, sigma, weights) = (parameter(0), parameter(1), parameter(2));
        parts.clear();
        parts.resize(x.len() + 3 * count, 0.0);
        if invalid_weight_row(weights).is_some() {
            return f64::NEG_INFINITY;
        }
        // per component: ln σ_c and the log contribution of a log density of 0, then this element's working values
        let mut buffer = smallvec::SmallVec::<[f64; 24]>::from_elem(0.0, 4 * count);
        let (ln_sigma, rest) = buffer.split_at_mut(count);
        let (ln_weight, rest) = rest.split_at_mut(count);
        let (densities, terms) = rest.split_at_mut(count);
        for c in 0..count {
            ln_sigma[c] = sigma[c].ln();
            ln_weight[c] = weights[c].ln();
        }
        let (dx, rest) = parts.split_at_mut(x.len());
        let (dm, rest) = rest.split_at_mut(count);
        let (ds, dw) = rest.split_at_mut(count);
        let mut log_prob = 0.0;
        for (&x, dx) in x.iter().zip(dx) {
            let density = |c: usize| {
                Gaussian::element_log_prob_and_gradient(x, mu[c], sigma[c], ln_sigma[c]).0
            };
            for c in 0..count {
                densities[c] = density(c);
                terms[c] = if weights[c] == 0.0 {
                    weighted_log_term(0.0, densities[c])
                } else {
                    ln_weight[c] + densities[c]
                };
            }
            let total = log_sum_exp(terms);
            log_prob += total;
            if !total.is_finite() {
                continue;
            }
            let mut sum = -0.0;
            for c in 0..count {
                let responsibility = (terms[c] - total).exp();
                let ratio = (densities[c] - total).exp();
                let [dxc, dmc, dsc] =
                    Gaussian::element_log_prob_and_gradient(x, mu[c], sigma[c], ln_sigma[c]).1;
                if wants_value {
                    sum += scale_derivative(responsibility, dxc);
                }
                dm[c] += scale_derivative(responsibility, dmc) * w;
                ds[c] += scale_derivative(responsibility, dsc) * w;
                dw[c] += ratio * w;
            }
            *dx = sum * w;
        }
        log_prob
    }
}
