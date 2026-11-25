//! A `CompiledModel` gives exactly the general path's log probability and gradient
//! (`Parameterisation::log_prob_and_gradient_compiled` against `Parameterisation::log_prob_and_gradient`).

use keanu_distributions::KeanuRng;
use keanu_graph::op::DistributionKind;
use keanu_graph::{DoubleVar, Graph, GraphBuilder, Model, NodeId, Parameterisation, Space, State};
use keanu_tensor::{BoolTensor, DoubleTensor, IntTensor};
use std::sync::Arc;

/// A model with nodes of many distributions and deterministic ops of every kind the compiled program handles:
/// element-wise unary and binary ops with broadcasting, a gather along constant indices, stacking, concatenation,
/// slicing and reshaping, ops it runs through their general rules (a matrix product, a sum, a `where` with a branch
/// that is −∞ where it isn't selected) and a factor. Latents are sampled from their priors.
fn model(seed: u64) -> (Arc<Graph>, State, Model, Vec<NodeId>) {
    let b = GraphBuilder::new();
    let a = b.gaussian_with_shape(&[3], 0.0, 1.0);
    let s = b.gamma(1.0, 2.0);
    let h = b.half_gaussian(s);
    let e = b.exponential(1.5);
    let bt = b.beta(2.0, 3.0);
    let ln = b.log_normal(0.0, 0.5);
    let c = b.cauchy(a, h);
    let dir = b.dirichlet(DoubleTensor::vector(vec![1.0, 2.0, 3.0]));
    let p = b.poisson(s);
    b.observe(p, IntTensor::scalar(3));
    let bin = b.binomial(bt, 10);
    b.observe(bin, IntTensor::scalar(4));
    // element-wise with broadcasting, a gather and data movement
    let picked = a.gather(0, b.int_constant(IntTensor::vector(vec![2, 0, 0, 1])));
    let stacked = b.stack(0, &[a, c]).slice("1:, :").reshape(&[3]);
    let joined = b.concat(0, &[picked, stacked]);
    let shifted = (joined * s - ln).exp().ln_1p() / (e + 1.0) + dir.take(&[1]);
    // general ops: a matrix product, a sum, and a where whose unselected branch is impossible
    let m = b.constant(
        DoubleTensor::new(&[2, 7], (0..14).map(|i| (i as f64 * 0.3).sin()).collect()).unwrap(),
    );
    let projected = m.matmul(shifted.reshape(&[7, 1])).reshape(&[2]);
    let total = shifted.sum();
    let guarded = b.where_(total.gt(-1e9), projected, (projected - 1e12).ln());
    let y = b.gaussian(guarded, e + total.abs() * 0.01 + 0.5);
    b.observe(y, DoubleTensor::vector(vec![0.5, -0.2]));
    // Student-t terms from the registers: scalar parameters, a location and scale broadcast over the value, and a
    // scale per element
    let nu = b.log_normal(1.5, 0.5);
    let t = b.location_scale_student_t(nu, shifted.slice(":3") * 0.5, s);
    b.observe(t, DoubleTensor::vector(vec![0.4, -1.1, 2.5]));
    let lt = b.location_scale_student_t_with_shape(&[2, 3], nu, a, h + 0.1);
    b.factor(-(lt * lt).sum() * 0.05);
    let per_element = b.location_scale_student_t(nu + e, a, (a * 0.3).exp());
    b.observe(per_element, DoubleTensor::vector(vec![0.1, 0.7, -0.6]));
    b.factor(-(a * a).sum() * 0.1);
    let (graph, mut state) = b.build().unwrap();
    let all: Vec<_> = graph.ids().collect();
    state
        .lazy_eval(&graph, &all, &mut KeanuRng::seed_from_u64(seed))
        .unwrap();
    let graph = Arc::new(graph);
    let model = Model::new(graph.clone(), &state).unwrap();
    let latents = model.continuous_latents().to_vec();
    (graph, state, model, latents)
}

/// Compares the two paths at points around the state's.
fn assert_identical(param: &Parameterisation<'_>, state: &State, label: &str) {
    let mut compiled = param.compile(state).expect("the model compiles");
    let mut general_state = state.clone();
    let start = param.from_state(state).unwrap();
    for k in 0..8 {
        let z: Vec<f64> = start
            .iter()
            .enumerate()
            .map(|(i, &x)| x + 0.2 * k as f64 * (i as f64 * 1.3 + k as f64).sin())
            .collect();
        for jacobian in [true, false] {
            let general = param.log_prob_and_gradient(&z, jacobian, &mut general_state);
            let fast = param.log_prob_and_gradient_compiled(&mut compiled, &z, jacobian, state);
            // an invalid value (a Dirichlet's off the simplex, in constrained space) is an error on both
            let (Ok((lp, g)), Ok((clp, cg))) = (&general, &fast) else {
                assert_eq!(
                    format!("{:?}", fast.err()),
                    format!("{:?}", general.err()),
                    "{label} point {k}"
                );
                continue;
            };
            let (lp, g, clp, cg) = (*lp, g.clone(), *clp, cg.clone());
            // the allocation-free form gives the same numbers
            let mut into = vec![f64::NAN; z.len()];
            let (ilp, possible) = param
                .log_prob_and_gradient_compiled_into(&mut compiled, &z, jacobian, state, &mut into)
                .unwrap();
            assert_eq!(ilp.to_bits(), clp.to_bits(), "{label} point {k}: into");
            assert_eq!(possible, cg.is_some(), "{label} point {k}: into");
            if let Some(cg) = &cg {
                let cg: Vec<u64> = cg.iter().map(|x| x.to_bits()).collect();
                let into: Vec<u64> = into.iter().map(|x| x.to_bits()).collect();
                assert_eq!(into, cg, "{label} point {k}: into");
            }
            assert_eq!(
                clp.to_bits(),
                lp.to_bits(),
                "{label} point {k}: {clp} vs {lp}"
            );
            match (g, cg) {
                (Some(g), Some(cg)) => {
                    let g: Vec<u64> = g.iter().map(|x| x.to_bits()).collect();
                    let cg: Vec<u64> = cg.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(cg, g, "{label} point {k}");
                }
                (None, None) => {}
                (g, cg) => panic!("{label} point {k}: {g:?} vs {cg:?}"),
            }
        }
    }
}

#[test]
fn the_compiled_model_matches_the_general_path_exactly() {
    for seed in 0..10 {
        let (_, state, model, _) = model(seed);
        for space in [Space::Unconstrained, Space::Constrained] {
            let param = Parameterisation::with_space(&model, &state, space).unwrap();
            assert_identical(&param, &state, &format!("seed {seed}, {space:?}"));
        }
    }
}

#[test]
fn a_compiled_block_reads_the_other_latents_from_the_state() {
    for seed in 0..5 {
        let (_, mut state, model, latents) = model(seed);
        let block = &latents[..3];
        let param =
            Parameterisation::for_latents(&model, &state, block, Space::Unconstrained).unwrap();
        assert_identical(&param, &state, &format!("seed {seed}, block"));
        // another step moves a latent outside the block: the compiled model follows the state
        let other = latents[4];
        let value = state.f64(other).unwrap().clone();
        let mut graph_state = state.clone();
        graph_state
            .set(model.graph(), other, value.map(|v| v * 0.9))
            .unwrap();
        graph_state.cascade(model.graph(), &[other]).unwrap();
        state = graph_state;
        assert_identical(&param, &state, &format!("seed {seed}, block after a move"));
    }
}

#[test]
fn an_impossible_point_is_impossible_on_both_paths() {
    let b = GraphBuilder::new();
    let x = b.uniform(0.0, 1.0);
    let y = b.gaussian(x, 1.0);
    b.observe(y, DoubleTensor::scalar(0.3));
    b.set_value(x, DoubleTensor::scalar(0.5));
    let (graph, state) = b.build().unwrap();
    let model = Model::new(graph, &state).unwrap();
    let param = Parameterisation::with_space(&model, &state, Space::Constrained).unwrap();
    let mut compiled = param.compile(&state).unwrap();
    let (lp, g) = param
        .log_prob_and_gradient_compiled(&mut compiled, &[1.5], true, &state)
        .unwrap();
    assert_eq!(lp, f64::NEG_INFINITY);
    assert!(g.is_none());
    let (lp, g) = param
        .log_prob_and_gradient(&[1.5], true, &mut state.clone())
        .unwrap();
    assert_eq!(lp, f64::NEG_INFINITY);
    assert!(g.is_none());
}

/// The paths agree at points around the state's.
fn check(b: GraphBuilder, seed: u64, label: &str) {
    let (graph, mut state) = b.build().unwrap();
    let all: Vec<_> = graph.ids().collect();
    state
        .lazy_eval(&graph, &all, &mut KeanuRng::seed_from_u64(seed))
        .unwrap();
    let graph = Arc::new(graph);
    let model = Model::new(graph, &state).unwrap();
    for space in [Space::Unconstrained, Space::Constrained] {
        let param = Parameterisation::with_space(&model, &state, space).unwrap();
        assert_identical(&param, &state, &format!("{label}, seed {seed}, {space:?}"));
        // every term weighted
        let weights: Vec<_> = model
            .graph()
            .ids()
            .filter(|&id| model.graph()[id].is_probabilistic())
            .enumerate()
            .map(|(i, id)| (id, 0.3 + 0.7 * i as f64))
            .collect();
        let param = param.with_weights(weights).unwrap();
        assert_identical(&param, &state, &format!("{label}, weighted, seed {seed}"));
    }
}

#[test]
fn a_bernoulli_logit_term_matches_for_any_logit() {
    for seed in 0..5 {
        let b = GraphBuilder::new();
        let a = b.gaussian_with_shape(&[6], 0.0, 1.0);
        let scale = b.log_normal(0.0, 1.0);
        // from far below 0 to far above, through 0 itself
        let stretch = b.constant(DoubleTensor::vector(vec![
            -900.0, -30.0, 0.0, 1.0, 40.0, 900.0,
        ]));
        let y = b.bernoulli_logit(a * scale * stretch);
        b.observe(
            y,
            BoolTensor::vector(vec![true, false, true, false, true, false]),
        );
        // one logit broadcast to a vector, and a row of logits to a matrix
        let shared = b.bernoulli_logit_with_shape(&[3], scale);
        b.observe(shared, BoolTensor::vector(vec![true, false, true]));
        let rows = b.bernoulli_logit_with_shape(&[2, 6], a);
        b.observe(
            rows,
            BoolTensor::new(&[2, 6], (0..12).map(|i| i % 3 == 0).collect()).unwrap(),
        );
        check(b, seed, "bernoulli logit");
    }
}

#[test]
fn a_gaussian_mixture_term_matches() {
    for seed in 0..5 {
        for weights in [vec![0.2, 0.5, 0.3], vec![0.0, 0.4, 0.6]] {
            let b = GraphBuilder::new();
            let means = b.gaussian_with_shape(&[3], 0.0, 3.0);
            let sigmas = b.half_gaussian_with_shape(&[3], 2.0);
            // latent weights, and fixed ones (one of them 0)
            let w = b.dirichlet(DoubleTensor::vector(vec![2.0, 1.0, 3.0]));
            let fixed = b.constant(DoubleTensor::vector(weights));
            for weights in [w, fixed] {
                let y: DoubleVar = b.mixture_with_shape(
                    &[2, 3],
                    DistributionKind::Gaussian,
                    &[means.id(), sigmas.id()],
                    weights,
                );
                b.observe(
                    y,
                    DoubleTensor::new(&[2, 3], vec![0.1, -4.0, 2.0, 60.0, 0.0, -1.5]).unwrap(),
                );
            }
            // a latent mixture value, and a shared scale (which the general code computes)
            let _latent: DoubleVar = b.mixture_with_shape(
                &[4],
                DistributionKind::Gaussian,
                &[means.id(), sigmas.id()],
                w,
            );
            let shared = b.half_gaussian(1.0);
            let _general: DoubleVar = b.mixture_with_shape(
                &[2],
                DistributionKind::Gaussian,
                &[means.id(), shared.id()],
                w,
            );
            check(b, seed, "mixture");
        }
    }
}

#[test]
fn scans_match() {
    for seed in 0..5 {
        let b = GraphBuilder::new();
        let first = b.gaussian(0.0, 1.0);
        let phi = b.beta(3.0, 2.0);
        let sigma = b.half_gaussian(1.0);
        let eps = b.gaussian_with_shape(&[7], 0.0, 1.0);
        let data = b.constant(DoubleTensor::vector(
            (0..7).map(|i| (i as f64).cos()).collect(),
        ));
        // constants, per-step inputs (latent and not), one parent used twice, and non-linear ops
        let h = b.scan(first, &[eps * sigma, data], &[phi, phi], |_, h, x, c| {
            c[0] * h + x[0] + (x[1] * c[1]).tanh() * (h * h + 1.0).ln() - (x[0] - h) * 0.1
        });
        let y = b.gaussian_with_shape(&[7], h, (h * 0.1).exp());
        b.observe(y, DoubleTensor::vector(vec![0.3; 7]));
        // a body that doesn't use its carry, and one whose output is its input
        let ignores = b.scan(first, &[eps], &[sigma], |_, _, x, c| x[0] / c[0]);
        let copies = b.scan(sigma, &[eps], &[], |_, _, x, _| x[0]);
        let guarded = b.scan(first, &[data], &[phi], |_, h, x, c| {
            h * 0.5 + c[0] / (x[0] + 2.0)
        });
        // one step is infinite, and not selected
        let zeros = b.constant(DoubleTensor::vector(vec![
            1.0, 2.0, 0.0, 1.0, -1.0, 3.0, 1.0,
        ]));
        let infinite = b.scan(first, &[zeros], &[phi], |_, _, x, c| {
            c[0] / (c[0] * x[0]) + c[0]
        });
        let selected = b.where_((zeros * zeros).gt(0.0), infinite, zeros);
        b.factor(-(selected * selected).sum() * 0.1);
        b.factor(
            -((ignores * 0.1) * ignores).sum() - (copies * copies).sum() * 0.2 - guarded.sum(),
        );
        check(b, seed, "scan");
    }
}

#[test]
fn broadcasting_folded_constants_and_repeated_operands_match() {
    for seed in 0..5 {
        let b = GraphBuilder::new();
        let row = b.gaussian_with_shape(&[4], 0.0, 1.0);
        let column = b.gaussian_with_shape(&[3, 1], 0.0, 1.0);
        let s = b.half_gaussian(1.0);
        // computed from constants alone, so computed once
        let x = b.constant(DoubleTensor::vector(vec![0.1, 0.5, 1.5, 2.5]));
        let fixed = (x.reshape(&[4, 1]) - x.reshape(&[1, 4])) * 2.0;
        let squared = (fixed / s) * (fixed / s);
        let k = (squared * -0.5).exp().sum();
        // rows and columns broadcast against each other (rows repeated, elements repeated), in both positions and
        // with an operand that already has a cotangent, plus one broadcast in the middle
        let outer = column * row - row / (column * column + 1.0);
        let cube = row.reshape(&[2, 1, 2]) * b.gaussian_with_shape(&[2, 3, 1], 0.0, 1.0);
        let twice = row * row + (row - row) + row;
        let mu = outer + twice;
        let y = b.gaussian(mu, s + 0.5);
        b.observe(y, DoubleTensor::zeros(&[3, 4]));
        // a Gaussian whose parameters are broadcast over its value, and powers of latents
        let z = b.gaussian_with_shape(&[3, 4], column, (row * 0.2).exp());
        b.factor(-(z * cube.sum()).pow(2.0).sum() * 0.01 - s.pow(column).sum() - k * 0.1);
        b.factor(-(cube * cube).sum_axes(&[1]).sum() * 0.1);
        let identity = column.sum_axes(&[-1]);
        b.factor(-(identity * identity).sum() * 0.1);
        check(b, seed, "broadcast");
    }
}

#[test]
fn cotangents_added_to_earlier_ones_and_masked_branches_match() {
    for seed in 0..10 {
        let b = GraphBuilder::new();
        let a = b.gaussian_with_shape(&[3], 0.0, 1.0);
        let c = b.gaussian_with_shape(&[2, 1], 0.0, 1.0);
        // each element of `a` read several times, and each of `c` from several rows
        let picked = a.gather(
            0,
            b.int_constant(IntTensor::vector(vec![2, 0, 0, 1, 0, 2, 0])),
        );
        let spread = c * b.constant(
            DoubleTensor::new(
                &[3, 2, 4],
                (0..24).map(|i| (i as f64 * 0.7).sin()).collect(),
            )
            .unwrap(),
        );
        b.factor(-(picked * picked * 0.3).sum() - (spread * spread).sum() * 0.1);
        // used after those, so that they already have a cotangent when the reverse pass reaches them
        let total = (a * 0.37).exp().sum() + (c * 0.71).exp().sum();
        // a branch that is −∞ with an infinite derivative, where it isn't selected
        let guarded = b.where_(total.gt(-1e9), a, (a * 0.0).ln());
        let divided = b.where_(total.gt(-1e9), c, c / (c * 0.0));
        let y = b.gaussian(guarded.sum() + divided.sum(), total);
        b.observe(y, DoubleTensor::scalar(0.4));
        check(b, seed, "cotangents");
    }
}

#[test]
fn nodes_without_a_value_in_the_state_match() {
    let build = || {
        let b = GraphBuilder::new();
        let a = b.gaussian_with_shape(&[2], 0.0, 1.0);
        let s = b.half_gaussian(1.0);
        b.set_value(a, DoubleTensor::vector(vec![0.3, -0.4]));
        b.set_value(s, DoubleTensor::scalar(0.8));
        let x = b.constant(DoubleTensor::vector(vec![0.1, 0.5]));
        // from constants alone: read by kernels, a term and an op computed by its general rules
        let fixed = (x * 2.0).exp() + x;
        let matrix = fixed.reshape(&[1, 2]);
        let y = b.gaussian(
            a * fixed + matrix.matmul(a.reshape(&[2, 1])).sum(),
            fixed * s,
        );
        b.observe(y, DoubleTensor::vector(vec![0.2, 0.9]));
        // from an observed value, which is not a constant
        let seen = b.gaussian(0.0, 1.0);
        b.observe(seen, DoubleTensor::scalar(0.6));
        b.factor(-(a * seen.exp() * (seen * 2.0)).sum());
        b.build().unwrap()
    };
    let (graph, state) = build();
    let missing = graph.ids().filter(|&id| state.value(id).is_none()).count();
    assert!(missing > 5, "the deterministic nodes have no value");
    let model = Model::new(graph, &state).unwrap();
    let param = Parameterisation::new(&model, &state).unwrap();
    assert_identical(&param, &state, "missing values");
    // (and they agree on a possible point)
    let z = param.from_state(&state).unwrap();
    let mut compiled = param.compile(&state).unwrap();
    let (log_prob, gradient) = param
        .log_prob_and_gradient_compiled(&mut compiled, &z, true, &state)
        .unwrap();
    assert!(log_prob.is_finite() && gradient.is_some());
}

#[test]
fn scale_priors_and_vector_gaussians_match() {
    for seed in 0..5 {
        let b = GraphBuilder::new();
        let top = b.half_cauchy(2.0);
        let scales = b.half_cauchy_with_shape(&[3], top);
        let sigma = b.half_gaussian_with_shape(&[3], scales);
        let widths = b.log_normal_with_shape(&[3], sigma, top + 0.1);
        // a covariance from the latents
        let identity = b.constant(DoubleTensor::eye(3).unwrap());
        let covariance = identity * widths + identity + 0.2;
        let mu = b.gaussian_with_shape(&[3], 0.0, 1.0);
        let y = b.multivariate_gaussian(mu, covariance);
        b.observe(y, DoubleTensor::vector(vec![0.4, -1.0, 2.0]));
        check(b, seed, "scale priors");
    }
}
