//! The functions of one element give exactly what the tensor functions do.

use keanu_distributions::{
    BernoulliLogit, HalfCauchy, HalfGaussian, LocationScaleStudentT, LogNormal,
};
use keanu_tensor::{BoolTensor, DoubleTensor};

/// The same number: the same bits, or both NaN, or zeros of either sign.
fn assert_same(a: f64, b: f64, label: &str) {
    assert!(
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) || (a == 0.0 && b == 0.0),
        "{label}: {a:e} vs {b:e}"
    );
}

const VALUES: [f64; 17] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.3,
    -2.7,
    1e-12,
    -1e-160,
    5e-324,
    42.0,
    -900.0,
    1e8,
    -1e150,
    1e200,
    1e308,
    f64::INFINITY,
    f64::NAN,
];
const POSITIVE: [f64; 12] = [
    1.0, 0.2, 3.7, 1e-9, 1e-200, 5e-324, 88.0, 99_999.0, 1e5, 1e10, 1e300, -1.0,
];

#[test]
fn a_student_t_element_with_its_common_parts_is_the_element() {
    for x in VALUES {
        for mu in VALUES {
            for nu in POSITIVE.into_iter().chain([0.0, f64::INFINITY, f64::NAN]) {
                for sigma in POSITIVE.into_iter().chain([0.0, f64::INFINITY, f64::NAN]) {
                    let label = format!("x {x:e}, nu {nu:e}, mu {mu:e}, sigma {sigma:e}");
                    let (lp, d) =
                        LocationScaleStudentT::element_log_prob_and_gradient(x, nu, mu, sigma);
                    let common = LocationScaleStudentT::element_common(nu, sigma);
                    let (fast, fd) =
                        LocationScaleStudentT::element_log_prob_and_gradient_with(x, mu, &common);
                    assert_same(fast, lp, &label);
                    for i in 0..4 {
                        assert_same(fd[i], d[i], &format!("{label}, derivative {i}"));
                    }
                }
            }
        }
    }
}

#[test]
fn the_elements_are_the_tensor_functions() {
    let one = DoubleTensor::scalar;
    for x in VALUES.into_iter().chain(POSITIVE) {
        for s in POSITIVE {
            let label = format!("x {x:e}, scale {s:e}");
            let half = HalfGaussian::new(one(s));
            let g = half.d_log_prob(&one(x)).unwrap();
            let (lp, d) = HalfGaussian::element_log_prob_and_gradient(x, s);
            assert_same(lp, half.log_prob(&one(x)).unwrap().as_slice()[0], &label);
            assert_same(d[0], g.x.as_slice()[0], &label);
            assert_same(d[1], g.sigma.as_slice()[0], &label);

            let half = HalfCauchy::new(one(s));
            let g = half.d_log_prob(&one(x)).unwrap();
            let (lp, d) = HalfCauchy::element_log_prob_and_gradient(x, s);
            assert_same(lp, half.log_prob(&one(x)).unwrap().as_slice()[0], &label);
            assert_same(d[0], g.x.as_slice()[0], &label);
            assert_same(d[1], g.scale.as_slice()[0], &label);

            for mu in [0.0, -1.3, 4.0] {
                let log_normal = LogNormal::new(one(mu), one(s));
                let g = log_normal.d_log_prob(&one(x)).unwrap();
                let (lp, d) = LogNormal::element_log_prob_and_gradient(x, mu, s);
                assert_same(
                    lp,
                    log_normal.log_prob(&one(x)).unwrap().as_slice()[0],
                    &label,
                );
                assert_same(d[0], g.x.as_slice()[0], &label);
                assert_same(d[1], g.mu.as_slice()[0], &label);
                assert_same(d[2], g.sigma.as_slice()[0], &label);
            }
        }
        for value in [true, false] {
            let bernoulli = BernoulliLogit::new(one(x));
            let y = BoolTensor::scalar(value);
            let (lp, d) = BernoulliLogit::element_log_prob_and_gradient(value, x);
            let label = format!("logit {x:e}, {value}");
            assert_same(lp, bernoulli.log_prob(&y).unwrap().as_slice()[0], &label);
            assert_same(
                d,
                bernoulli.d_log_prob(&y).unwrap().logit.as_slice()[0],
                &label,
            );
        }
    }
}
