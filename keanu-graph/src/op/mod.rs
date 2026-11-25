//! Node operations: what each node computes from its parents' values.

pub(crate) mod bessel;
mod distribution;
mod distribution_hvp;
mod element_tape;
mod enumerate;
pub(crate) mod eval;
mod hmm;
mod inflated;
pub(crate) mod log_density;
pub(crate) mod mixture;
mod mixture_of;
mod nested;
mod ode;
mod scan;
pub(crate) mod scan_tape;
mod shape;
mod simulator;
mod transformed;
mod wrappers;

pub(crate) use distribution::LogProbGradientParts;
pub use distribution::{
    CustomDistribution, CustomGradient, DistributionKind, DistributionOp, Support,
};
pub(crate) use eval::eval;
pub use nested::Nested;
pub use ode::OdeBody;
pub use scan::ScanBody;
pub(crate) use shape::{check_element_count, output_type};
pub use simulator::{Simulator, SimulatorFn};
pub use transformed::ElementBijector;

use crate::error::Result;
use crate::value::{DType, Value};
use std::fmt;
use std::sync::Arc;

/// Element-wise unary operations. All apply to f64; `Abs`, `Neg` and `Sign` also apply to i64.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnaryOp {
    /// |x|.
    Abs,
    /// -x.
    Neg,
    /// Sign (not differentiable).
    Sign,
    /// 1 / x.
    Reciprocal,
    /// Eˣ.
    Exp,
    /// 2ˣ.
    Exp2,
    /// Eˣ - 1.
    ExpM1,
    /// Natural logarithm.
    Ln,
    /// Ln(1 + x).
    Ln1p,
    /// Base 2 logarithm.
    Log2,
    /// Base 10 logarithm.
    Log10,
    /// Square root.
    Sqrt,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Tangent.
    Tan,
    /// Arc sine.
    Asin,
    /// Arc cosine.
    Acos,
    /// Arc tangent.
    Atan,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Hyperbolic tangent.
    Tanh,
    /// Inverse hyperbolic sine.
    Asinh,
    /// Inverse hyperbolic cosine.
    Acosh,
    /// Inverse hyperbolic tangent.
    Atanh,
    /// 1 / (1 + e⁻ˣ).
    Sigmoid,
    /// Floor (not differentiable).
    Floor,
    /// Ceiling (not differentiable).
    Ceil,
    /// Round half away from zero (not differentiable).
    Round,
    /// Ln Γ(x).
    LnGamma,
    /// Digamma ψ(x).
    Digamma,
    /// Trigamma ψ₁(x).
    Trigamma,
    /// The error function erf(x).
    Erf,
    /// The complementary error function erfc(x) = 1 - erf(x).
    Erfc,
    /// The inverse error function erf⁻¹(x), for -1 <= x <= 1.
    ErfInv,
    /// Ln Φ(x), the log of the standard normal CDF, accurate deep in the lower tail.
    LogNdtr,
    /// The standard normal quantile function Φ⁻¹(p), for 0 <= p <= 1.
    Ndtri,
    /// Ln(1 + eˣ).
    Softplus,
    /// Ln(p / (1 - p)), for 0 <= p <= 1.
    Logit,
    /// Ln(1 - eˣ), for x <= 0.
    Log1mExp,
    /// The principal branch W₀(x) of the Lambert W function (w >= −1 with w eʷ = x), for x >= −1/e.
    LambertW0,
    /// The lower branch W₋₁(x) of the Lambert W function (w <= −1 with w eʷ = x), for −1/e <= x < 0.
    LambertWm1,
}

impl UnaryOp {
    pub(crate) fn applies_to_integers(self) -> bool {
        matches!(self, Self::Abs | Self::Neg | Self::Sign)
    }
}

/// Element-wise binary operations with broadcasting. `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Max` and `Min` apply to f64
/// and i64; `Rem` to i64 only; the rest to f64 only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinaryOp {
    /// A + b.
    Add,
    /// A - b.
    Sub,
    /// A × b.
    Mul,
    /// A / b (integer division truncates; division by zero is an error).
    Div,
    /// Aᵇ.
    Pow,
    /// The larger of a and b (NaN if either is NaN).
    Max,
    /// The smaller of a and b (NaN if either is NaN).
    Min,
    /// Remainder with the sign of the dividend (integers).
    Rem,
    /// Atan2(b, a).
    Atan2,
    /// Ln(eᵃ + eᵇ).
    LogAddExp,
    /// Log₂(2ᵃ + 2ᵇ).
    LogAddExp2,
    /// B × ln(a), taken as 0 where b is 0.
    SafeLnTimes,
    /// Ln B(a, b), the log of the beta function, for a, b > 0.
    LogBeta,
    /// Owen's T function T(h, a) of h (left) and a (right), as
    /// [`special::owens_t`](keanu_tensor::special::owens_t).
    OwensT,
}

/// Element-wise special functions of x with a constant real order ν: see [`Op::Bessel`]. Each is differentiable
/// to second order in x; ν is a constant of the op, so there are no derivatives in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BesselOp {
    /// K_ν(x), the modified Bessel function of the second kind, for x >= 0 and any real ν (K_{−ν} = K_ν), as
    /// [`special::bessel_k`](keanu_tensor::special::bessel_k).
    K,
    /// Ln K_ν(x), without overflow or underflow, as [`special::log_bessel_k`](keanu_tensor::special::log_bessel_k).
    LogK,
    /// Ln I_ν(x), the log of the modified Bessel function of the first kind, for x >= 0 and ν >= 0, as
    /// [`special::log_bessel_i`](keanu_tensor::special::log_bessel_i).
    LogI,
    /// The Matérn correlation function 2^{1−ν}/Γ(ν) x^ν K_ν(x) for x >= 0 and ν > 0: 1 at x = 0, decreasing to 0,
    /// computed in logs so that it neither overflows nor underflows. With x = √(2ν) r/ℓ it is the Matérn kernel's
    /// correlation at distance r and length scale ℓ (see [`Kernel::matern`](crate::gp::Kernel::matern)).
    Matern,
}

/// Element-wise comparisons with broadcasting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CompareOp {
    /// A > b.
    Gt,
    /// A >= b.
    Ge,
    /// A < b.
    Lt,
    /// A <= b.
    Le,
    /// A == b.
    Eq,
    /// A != b.
    Ne,
}

/// Element-wise boolean logic with broadcasting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LogicOp {
    /// Logical and.
    And,
    /// Logical or.
    Or,
    /// Logical exclusive or.
    Xor,
}

/// Element-wise tests of f64 values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Predicate {
    /// Whether NaN.
    IsNan,
    /// Whether not NaN.
    NotNan,
    /// Whether finite.
    IsFinite,
    /// Whether ±infinity.
    IsInfinite,
    /// Whether +infinity.
    IsPositiveInfinity,
    /// Whether -infinity.
    IsNegativeInfinity,
}

/// Reductions. `Mean`, `StdDev` and `LogSumExp` apply to f64 only. `Max`, `Min` and `StdDev` reduce over every
/// dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReduceOp {
    /// Sum.
    Sum,
    /// Product.
    Product,
    /// Mean.
    Mean,
    /// The larger of a and b (NaN if either is NaN).
    Max,
    /// The smaller of a and b (NaN if either is NaN).
    Min,
    /// Sample standard deviation.
    StdDev,
    /// ln Σ eˣ, computed stably by shifting by the maximum (-∞ if every element is -∞).
    LogSumExp,
}

/// Running accumulations along an axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CumulativeOp {
    /// Cumulative sum.
    CumSum,
    /// Cumulative product.
    CumProd,
}

/// Index of the largest or smallest element. The NaN-ignoring variants apply to f64 over every dimension only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ArgOp {
    /// Index of the largest element (the first NaN wins).
    ArgMax,
    /// Index of the smallest element (the first NaN wins).
    ArgMin,
    /// Index of the largest element, ignoring NaN.
    NanArgMax,
    /// Index of the smallest element, ignoring NaN.
    NanArgMin,
}

/// The function of a lambda node.
pub type LambdaFn = dyn Fn(&[&Value]) -> std::result::Result<Value, String> + Send + Sync;

/// The Jacobian of a lambda: for each parent, ∂output/∂parent shaped `[output shape..., parent shape...]`
/// (`None` for parents the output doesn't depend on differentiably, e.g. non-f64 parents).
pub type LambdaJacobianFn = dyn Fn(&[&Value]) -> std::result::Result<Vec<Option<keanu_tensor::DoubleTensor>>, String>
    + Send
    + Sync;

/// A node computed by a user supplied function of its parents' values.
#[derive(Clone)]
pub struct Lambda {
    pub(crate) name: String,
    pub(crate) function: Arc<LambdaFn>,
    pub(crate) jacobian: Option<Arc<LambdaJacobianFn>>,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
}

impl fmt::Debug for Lambda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lambda")
            .field("name", &self.name)
            .field("differentiable", &self.jacobian.is_some())
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .finish()
    }
}

/// The operation a node performs. Parents are listed in the order each variant documents.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Op {
    /// No parents.
    Constant(Value),
    /// Parents: `input`
    Unary(UnaryOp),
    /// Parents: `left`, `right`
    Binary(BinaryOp),
    /// Parents: `left`, `right` -> bool
    Compare(CompareOp),
    /// Parents: `left`, `right` -> f64 (1.0 where the comparison holds), f64 only
    Mask(CompareOp),
    /// Parents: `left`, `right` -> bool, |left - right| <= epsilon
    ApproxEq(f64),
    /// Parents: `left`, `right`, bool
    Logic(LogicOp),
    /// Parents: `input`, bool
    Not,
    /// Parents: `input`, bool -> scalar bool
    All,
    /// Parents: `input`, bool -> scalar bool
    Any,
    /// Parents: `input`, f64 -> bool
    Predicate(Predicate),
    /// Parents: `input`. `axes: None` reduces every dimension.
    Reduce {
        /// The reduction.
        kind: ReduceOp,
        /// The axes to reduce over, or `None` for every axis.
        axes: Option<Vec<isize>>,
    },
    /// Parents: `input`, f64: (x - mean) / std_dev over every element
    Standardize,
    /// Parents: `input` -> the running sum or product along an axis (numpy's `cumsum` / `cumprod`)
    Cumulative {
        /// The accumulation.
        kind: CumulativeOp,
        /// The axis to accumulate along.
        axis: isize,
    },
    /// Parents: `input` -> i64. `axis: None` gives the flat index.
    /// Arg reduce.
    ArgReduce {
        /// Which arg reduction.
        kind: ArgOp,
        /// The axis, or `None` for the flat index over every element.
        axis: Option<isize>,
    },
    /// Parents: `input`, f64 -> eˣ normalised to sum to 1 along the axis (computed stably)
    Softmax {
        /// The axis to normalise along.
        axis: isize,
    },
    /// Parents: `input`, f64 -> the log of the softmax along the axis, x - logsumexp(x)
    LogSoftmax {
        /// The axis to normalise along.
        axis: isize,
    },
    /// Parents: `input`
    Reshape(Vec<isize>),
    /// Parents: `input`
    Permute(Vec<usize>),
    /// Parents: `input`
    Transpose,
    /// Parents: `input`
    Broadcast(Vec<usize>),
    /// Parents: `input`, numpy slice syntax
    Slice(String),
    /// Parents: `inputs...`
    Concat(isize),
    /// Parents: `input` -> the element at an index, as a scalar
    Take(Vec<usize>),
    /// Parents: `input`, `indices` (i64) -> the input's elements selected along an axis by index, as numpy's
    /// `take(input, indices, axis)`: shape `input[..axis] ++ indices ++ input[axis + 1..]`. Out of range indices are
    /// an evaluation error. Differentiable in the input only.
    Gather {
        /// The input axis the indices select along.
        axis: isize,
    },
    /// Parents: `input` (f64 or i64), `indices` (i64) -> the adjoint of [`Op::Gather`]: zeros of shape
    /// `input[..axis] ++ [size] ++ input[axis + k..]` (k the indices' rank) with each input element added at its
    /// index along `axis`, so repeated indices accumulate. Out of range indices are an evaluation error.
    /// Differentiable in the input only.
    ScatterAdd {
        /// The output axis the indices address.
        axis: isize,
        /// The output's length along that axis.
        size: usize,
    },
    /// Parents: `inputs...` of the same type and shape -> joined along a new axis
    Stack(isize),
    /// Parents: `input`
    Diag,
    /// Parents: `input`
    DiagPart,
    /// Parents: `input`, numpy's tril
    Tril(isize),
    /// Parents: `input`, numpy's triu
    Triu(isize),
    /// Parents: `input`
    /// Fill triangular.
    FillTriangular {
        /// Whether to fill the upper triangle.
        upper: bool,
        /// Whether to fill the lower triangle.
        lower: bool,
    },
    /// Parents: `input`
    /// Triangle part.
    TrianglePart {
        /// Whether to take the upper (rather than lower) triangle.
        upper: bool,
    },
    /// Parents: `left`, `right`, f64
    MatMul {
        /// Whether to transpose the left operand.
        transpose_left: bool,
        /// Whether to transpose the right operand.
        transpose_right: bool,
    },
    /// Parents: `left`, `right`, f64
    TensorMultiply {
        /// The left operand's axes to contract.
        left_axes: Vec<isize>,
        /// The right operand's axes they pair with.
        right_axes: Vec<isize>,
    },
    /// Parents: `input`, f64
    Inverse,
    /// Parents: `input`, f64
    Determinant,
    /// Parents: `input`, f64
    Cholesky,
    /// Parents: `input`, f64 (a lower Cholesky factor) -> the full symmetric inverse
    CholeskyInverse,
    /// Parents: `input`, f64 with shape `[..., m, n]` and m >= n. Returns the thin QR factors Q and R
    /// stacked on the row axis, with shape `[..., m + n, n]`.
    ThinQr,
    /// Parents: `matrix` (`[..., n, n]`), `rhs` (`[..., n, k]` or `[n]`), f64 -> X solving op(T) X = rhs, where T is
    /// the triangular matrix and op(T) is T or Tᵀ, as
    /// [`DoubleTensor::solve_triangular`](keanu_tensor::DoubleTensor::solve_triangular). Only T's lower (if `lower`) or upper triangle, diagonal included, is read, and only it receives gradients.
    /// Leading dimensions broadcast; an exactly zero diagonal element is an evaluation error.
    SolveTriangular {
        /// Whether T is lower (rather than upper) triangular.
        lower: bool,
        /// Whether to solve with Tᵀ rather than T.
        transpose: bool,
    },
    /// Parents: `matrix` (`[..., n, n]`), `rhs` (`[..., n, k]` or `[n]`), f64 -> X solving A X = rhs by LU
    /// factorisation, as [`DoubleTensor::solve`](keanu_tensor::DoubleTensor::solve). Leading dimensions broadcast; a
    /// singular matrix is an evaluation error.
    Solve,
    /// Parents: `input`, f64 -> ln |det| of each matrix (shape `[...]` from `[..., n, n]`), finite where the
    /// determinant would overflow; -∞ for a singular matrix. With [`Op::DeterminantSign`] it is numpy's `slogdet`.
    LogAbsDeterminant,
    /// Parents: `input`, f64 -> the sign of each matrix's determinant: 1, -1, or 0 if singular. Not differentiable
    /// (its derivative is zero wherever it is defined).
    DeterminantSign,
    /// Parents: `input`, f64 -> the eigenvalues (`[..., n]`, ascending) of each symmetric matrix, reading only its
    /// lower triangle, as [`DoubleTensor::eigh`](keanu_tensor::DoubleTensor::eigh).
    Eigvalsh,
    /// Parents: `input`, f64 -> the orthonormal eigenvectors (`[..., n, n]`, one per column, in the order of
    /// [`Op::Eigvalsh`]) of each symmetric matrix, reading only its lower triangle, each signed so its first
    /// component within a relative 1e-10 of the largest magnitude is positive. The eigenvectors and their gradients
    /// are discontinuous where that sign convention switches and at repeated eigenvalues, which give non-finite
    /// gradients.
    EighVectors,
    /// Parents: `input`, f64 -> the matrix exponential (`[..., n, n]`) of each square matrix, by scaling and
    /// squaring with Padé approximants, as [`DoubleTensor::matrix_exp`](keanu_tensor::DoubleTensor::matrix_exp).
    /// Its derivatives are the exponential's first and second Fréchet derivatives.
    MatrixExp,
    /// Parents: `input`, f64 (`[n]` or `[n, k]`) -> the product A·input (`[m]` or `[m, k]`) with a constant m × n
    /// sparse matrix A, as [`SparseMatrix::matvec`](keanu_tensor::SparseMatrix::matvec) and
    /// [`SparseMatrix::matmat`](keanu_tensor::SparseMatrix::matmat). It is linear in its parent: its Jacobian-vector
    /// product is A·ẋ, its vector-Jacobian product Aᵀ·ḡ and its second derivatives zero. See
    /// [`DoubleVar::sparse_matmul`](crate::DoubleVar::sparse_matmul).
    SparseMatMul(Arc<keanu_tensor::SparseMatrix>),
    /// Parents: `input`, f64 -> the special function `kind` of each element, with the constant real order ν
    /// (`order`), which must be finite and in the function's range (any for [`BesselOp::K`] and
    /// [`BesselOp::LogK`], ν >= 0 for [`BesselOp::LogI`] and ν > 0 for [`BesselOp::Matern`]). Differentiable to
    /// second order in its parent; x-derivatives come from the Bessel recurrences (DLMF 10.29.2) and the
    /// modified Bessel equation.
    Bessel {
        /// The function.
        kind: BesselOp,
        /// The order ν.
        order: f64,
    },
    /// Parents: `input` -> the given type. Numbers to bool are true where equal to 1; bool to numbers is a 0/1 mask;
    /// f64 to i64 truncates.
    Cast(DType),
    /// [predicate (bool), then, else], broadcasting
    Where,
    /// [selector (scalar i64), options...] -> the selected option's value
    Multiplexer,
    /// Parents: `conditions...`, `outcomes...`, `default`: the outcome whose key matches the conditions' scalar values (booleans
    /// as 0/1), or the default.
    Cpt {
        /// The number of condition parents.
        conditions: usize,
        /// The key (condition values) of each outcome, in order.
        keys: Vec<Vec<i64>>,
    },
    /// [operand (f64), mask (f64), value (scalar f64)]: operand with value where mask == 1.0
    SetWithMask,
    /// Parents: `input`, f64
    ReplaceNan(f64),
    /// Parents: `parent`, connected after creation
    Proxy,
    /// Parents: `parents...`
    Lambda(Lambda),
    /// [predicate (bool)] -> the predicate, failing evaluation if any element is false
    Assert(Option<String>),
    /// Parents: `parameters...` probabilistic
    Distribution(DistributionOp),
    /// Parents: `init`, `xs...`, `constants...`, f64 -> the general scan: runs the body graph once per step,
    /// threading the carry (starting at `init`) through the steps, and stacks the carries each step outputs, shape
    /// `[length, carry shape...]`. See [`ScanBody`].
    Scan(Arc<ScanBody>),
    /// Parents: `y0` (`[n]`), `times` (`[T]`), `t0` (scalar), `parameters...`, f64 -> the solution of the ODE
    /// dy/dt = f(t, y, parameters) with y(t0) = y0 at each output time, shape `[T, n]`, where f is the body graph.
    /// The times must be finite, strictly increasing and after `t0` whenever the node is evaluated. A solve that
    /// fails (the step limit, a step size underflow or a non-finite state) is [`GraphError::SolverFailed`], which
    /// models treat as an impossible point. Differentiable to first order by forward sensitivities in every parent;
    /// it has no second-order rule. See [`OdeBody`] and [`GraphBuilder::ode`](crate::GraphBuilder::ode).
    ///
    /// [`GraphError::SolverFailed`]: crate::GraphError::SolverFailed
    Ode(Arc<OdeBody>),
    /// Parents: `expr`, f64 -> the scalar sum of `expr`, which the joint log probability includes as a term (like
    /// PyMC's `Potential` or Stan's `target +=`). See [`GraphBuilder::factor`](crate::GraphBuilder::factor).
    Factor,
    /// Parents: `value`, then the distribution's parameters -> f64: the log density of each element of `value`
    /// under the distribution, broadcast with the parameters. Defined for the element-wise kinds (a distribution of
    /// one value per element with an element-wise density, or a truncated or censored one, and the Bernoulli), and
    /// for the linear Gaussian state space model, whose log density is the scalar log likelihood of the whole series;
    /// the value has the kind's value type (f64, i64, or bool for the Bernoulli). Differentiable, to
    /// second order, in its f64 parents. See
    /// [`GraphBuilder::log_density`](crate::GraphBuilder::log_density).
    LogDensity(DistributionKind),
}

/// Generates [`Op::name`] and [`Op::NAMES`] from one list of `pattern => "name"` arms, so that the list of names
/// can't miss a variant (the match in `name` is exhaustive).
macro_rules! op_names {
    ($($pattern:pat => $name:literal,)+) => {
        impl Op {
            /// Every op's [`name`](Self::name), in declaration order.
            pub const NAMES: &'static [&'static str] = &[$($name),+];

            /// A short name for error messages.
            pub fn name(&self) -> &'static str {
                match self {
                    $($pattern => $name,)+
                }
            }
        }
    };
}

op_names! {
    Op::Constant(_) => "constant",
    Op::Unary(_) => "unary",
    Op::Binary(_) => "binary",
    Op::Compare(_) => "compare",
    Op::Mask(_) => "mask",
    Op::ApproxEq(_) => "approx_eq",
    Op::Logic(_) => "logic",
    Op::Not => "not",
    Op::All => "all",
    Op::Any => "any",
    Op::Predicate(_) => "predicate",
    Op::Reduce { .. } => "reduce",
    Op::Standardize => "standardize",
    Op::Cumulative { .. } => "cumulative",
    Op::ArgReduce { .. } => "arg_reduce",
    Op::Softmax { .. } => "softmax",
    Op::LogSoftmax { .. } => "log_softmax",
    Op::Reshape(_) => "reshape",
    Op::Permute(_) => "permute",
    Op::Transpose => "transpose",
    Op::Broadcast(_) => "broadcast",
    Op::Slice(_) => "slice",
    Op::Concat(_) => "concat",
    Op::Take(_) => "take",
    Op::Gather { .. } => "gather",
    Op::ScatterAdd { .. } => "scatter_add",
    Op::Stack(_) => "stack",
    Op::Diag => "diag",
    Op::DiagPart => "diag_part",
    Op::Tril(_) => "tril",
    Op::Triu(_) => "triu",
    Op::FillTriangular { .. } => "fill_triangular",
    Op::TrianglePart { .. } => "triangle_part",
    Op::MatMul { .. } => "matmul",
    Op::TensorMultiply { .. } => "tensor_multiply",
    Op::Inverse => "inverse",
    Op::Determinant => "determinant",
    Op::Cholesky => "cholesky",
    Op::CholeskyInverse => "cholesky_inverse",
    Op::ThinQr => "thin_qr",
    Op::SolveTriangular { .. } => "solve_triangular",
    Op::Solve => "solve",
    Op::LogAbsDeterminant => "log_abs_determinant",
    Op::DeterminantSign => "determinant_sign",
    Op::Eigvalsh => "eigvalsh",
    Op::EighVectors => "eigh_vectors",
    Op::MatrixExp => "matrix_exp",
    Op::SparseMatMul(_) => "sparse_matmul",
    Op::Bessel { .. } => "bessel",
    Op::Cast(_) => "cast",
    Op::Where => "where",
    Op::Multiplexer => "multiplexer",
    Op::Cpt { .. } => "cpt",
    Op::SetWithMask => "set_with_mask",
    Op::ReplaceNan(_) => "replace_nan",
    Op::Proxy => "proxy",
    Op::Lambda(_) => "lambda",
    Op::Assert(_) => "assert",
    Op::Distribution(_) => "distribution",
    Op::Scan(_) => "scan",
    Op::Ode(_) => "ode",
    Op::Factor => "factor",
    Op::LogDensity(_) => "log_density",
}

impl Op {
    /// True for nodes whose value is a random draw (sampled from their distribution, or observed).
    pub fn is_probabilistic(&self) -> bool {
        matches!(self, Op::Distribution(_))
    }

    /// True for factor nodes, whose value is a term of the joint log probability (see [`Op::Factor`]).
    pub fn is_factor(&self) -> bool {
        matches!(self, Op::Factor)
    }

    /// True for simulator nodes: probabilistic nodes without a likelihood (see
    /// [`DistributionKind::Simulator`]).
    pub fn is_simulator(&self) -> bool {
        matches!(
            self,
            Op::Distribution(DistributionOp {
                kind: DistributionKind::Simulator(_),
                ..
            })
        )
    }
}

/// A tensor's elements broadcast to `shape`.
pub(super) fn broadcast(t: &keanu_tensor::DoubleTensor, shape: &[usize]) -> Result<Vec<f64>> {
    Ok(if t.shape() == shape {
        t.as_slice().to_vec()
    } else {
        t.broadcast_to(shape)?.into_vec()
    })
}

/// The error for a distribution parameter that is out of range, for the kinds built around another one.
pub(super) fn invalid_parameter<T>(message: String) -> Result<T> {
    Err(crate::error::GraphError::Distribution(
        keanu_distributions::DistributionError::InvalidParameter(message),
    ))
}

/// Internal: check a parent count when evaluating.
pub(crate) fn expect_parents(op: &Op, inputs: &[&Value], count: usize) -> Result<()> {
    if inputs.len() == count {
        Ok(())
    } else {
        Err(crate::error::GraphError::InvalidNode {
            op: op.name(),
            message: format!("expected {count} parents, got {}", inputs.len()),
        })
    }
}
