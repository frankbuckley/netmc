# Design

This guide follows a model from its definition to its draws. Read the code in the same order.
For planned changes to the public API, see the [API proposal](api-proposal.md).

## 1. A model records a graph

`model.Normal("mean", 0, 10)` returns an [`Expr`](../src/NetMC/Graph/Expr.cs), not a number. Arithmetic on expressions
creates more expressions, so a model becomes a graph that ends in one number: the log of the prior times the
likelihood.

Expressions are scalars or vectors. A scalar broadcasts against a vector, and `effect[group]` gives each observation
the value of its group.

An unknown smooth curve is an expression too. [`Hsgp`](../src/NetMC/GaussianProcess.cs) approximates a Gaussian process
by a weighted sum of fixed sine waves. The sampler sees only the weights, and each weight's prior says how much the
curve can wiggle at that frequency. When many inputs repeat in a call to `curve.At(ages)`, the graph uses one row
of wave heights per distinct age. An index restores the children's original order, and the backward pass adds
their contributions to the gradient at each age. To share a calculation that combines the input and the height,
pass it to `At` as in [GrowthCurve](../samples/GrowthCurve/Program.cs). Each child still has a separate likelihood term.

## 2. Every parameter gets an unbounded scale

NUTS moves through all real numbers, but a standard deviation must be positive and a probability cannot exceed 1. The
sampler therefore works with the logarithm of one and the logit of the other.
[`Transform`](../src/NetMC/Distributions/Transform.cs) converts between the scales. It adds the log Jacobian to the
density to correct for the change.

## 3. One backward pass gives the gradient

NUTS needs the gradient of the log density at every step.
[`GraphEvaluator`](../src/NetMC/Graph/GraphEvaluator.cs) calculates the graph forwards, then applies the chain rule
backwards from the result. That gives the derivative for every parameter in one pass.

[`Operations.cs`](../src/NetMC/Graph/Operations.cs) implements the chain rule for each operation. It uses
[`SpecialFunctions`](../src/NetMC/Graph/SpecialFunctions.cs) for functions such as the derivative of log gamma.
A distribution is written as a formula, so it needs no derivative of its own.

## 4. NUTS explores the posterior

[`Nuts`](../src/NetMC/Sampling/Nuts.cs) simulates a particle moving over the log density and stops when its path starts
to turn back. It knows nothing about models. Anything that implements
[`ILogDensity`](../src/NetMC/Sampling/ILogDensity.cs) can serve as its target. The public entry point is
`Model.Sample`. See [Hoffman and Gelman (2014)](https://jmlr.org/papers/v15/hoffman14a.html) for the original
algorithm and [Betancourt (2017)](https://arxiv.org/abs/1701.02434) for multinomial sampling along a trajectory.

[`Adaptation.cs`](../src/NetMC/Sampling/Adaptation.cs) tunes it during warm-up, using Stan's schedule. It estimates each
parameter's scale and sets the step size. [`Sampler`](../src/NetMC/Sampling/Sampler.cs) runs the chains in parallel.

## 5. Diagnostics say whether to trust the draws

Check three things in the results:

- **Divergences** should be zero. If there are any, raise `targetAccept` or rewrite the model.
- **Split R-hat** compares variation within and between half-chains. Aim for values below about 1.01.
- **Effective sample size** estimates how many independent draws would give a mean as precise. Aim for at least 400
  and check whether the resulting uncertainty is small enough for your question.

NetMC uses the raw draws for these diagnostics. A constant quantity or a chain with fewer than four draws gives
undefined diagnostics (`NaN`). Weighted summaries omit R-hat. Their effective sample size accounts for both the
weights and correlation between draws, and Pareto k says whether the weights can be trusted at all: see section 6.
Draws that an update moved count the same, so their summaries have R-hat again. Divergences and sampler statistics
always refer to the original fit.

## 6. An update reuses the draws

When data arrives about one more member of a population, the fit already holds most of the answer. `new Model(fit)`
starts a model from it. In that model, `Fitted("spread")` stands for a value the fit estimated, and a parameter is new:
one the fit did not have, such as the level of a child who joined later. The expressions of the fitted model belong to
that model, so the new one rejects them.

[`Reweighting`](../src/NetMC/Sampling/Reweighting.cs) draws new parameters from their priors conditional on each
fitted draw. It multiplies the existing weight by the likelihood of the new data. This is importance sampling.
It needs no gradient or warm-up.

The new parameters can depend on fitted values. For instance, the fitted spread can set the standard deviation
of a new member's level. The random numbers used to draw that level must be independent of those used in the fit.
Each chain and each successive update gets a separate stream, even when they all use the same seed.

The weights carry the new information, so every estimate in [`Posterior`](../src/NetMC/Posterior.cs) allows for them.
They also change what the population values mean: a weighted draw of the spread has learned from the new member too.

Increasing `drawsEach` gives more draws of the new parameters for each fitted draw. It cannot recover regions the
fit missed. If the new data favours values that the fit rarely reached, a few draws carry nearly all the weight, and
the estimates depend on which few they happened to be.

[`ParetoSmoothing`](../src/NetMC/Sampling/ParetoSmoothing.cs) guards against this, as
[Vehtari et al. (2024)](https://jmlr.org/papers/v25/19-556.html) describe. It fits a generalised Pareto distribution
to the largest weights and gives each the quantile of the fit that its rank expects. That steadies the estimates. The
shape of the fit, `ParetoK`, says how heavy the tail of the weights is. For S draws the estimates are reliable when it
is no more than 1 - 1 / log10(S), and never above 0.7. Above that, the summary says to fit again with all the data.
Check the effective sample size for each estimate too.

The posterior keeps the weights from before smoothing, in memory and in the file. A later update multiplies those
exact ratios, and smooths the result afresh.

When Pareto k is too high and the model has new parameters, [`ResampleMove`](../src/NetMC/Sampling/ResampleMove.cs)
rescues the update, as [Chopin (2002)](https://doi.org/10.1093/biomet/89.3.539) describes. It copies each draw in
proportion to its weight, so that every copy counts the same, then moves the copies apart with steps that leave the
posterior unchanged. NUTS moves the new parameters, holding the fitted values fixed. Metropolis–Hastings then proposes
the fitted values of other draws of the fit. Each move needs only the new prior and the new data, not the fitted
model, so it works on draws loaded from a file.

The moves choose fitted values only from the fit's draws. They cannot reach values that the fit never drew, and they
are slow when the new data ties new parameters to fitted values. A new group written as average + spread * deviation
is tied in this way: once the data fixes its rate, each deviation allows only some fitted values. Written in centred
form, as Normal(average, spread), it is not. In both cases the effective sample size and R-hat show it. To keep the
effective sample size honest, the moved draws follow the order of the fit's draws that they use, as weighted draws do.

`Save` and `Load` keep draws in a JSON file between the fit and the update. `Keep` drops unwanted variables but
retains weights, sampler statistics and the seed. Treat the file as sensitive if the data is sensitive. Loading
materialises the arrays in memory, so limit the size of files received from elsewhere before loading them.

The fitted curve stores the interval of its sine waves and the coefficients that had standard normal priors.
To reconstruct the same curve with `FittedGaussianProcess`, supply the original length scale and amplitude. Keep
their draws too if the fit estimated them.

## How it is tested

A faulty sampler usually still produces plausible numbers, so the tests compare it with known answers:

| What | Compared with |
| --- | --- |
| Derivatives | Finite differences |
| Densities and special functions | SciPy and Python's `math` module |
| Posteriors | Exact answers, for models that have them |
| Random draws from a distribution | SciPy's quantiles |
| Updates | Exact answers, and a fit that includes the new data |
| Updates that resample and move | Exact answers when the weights fail, and a fit that includes a large new group |
| Pareto smoothing | ArviZ, and tails of known shape |
| Estimates from weighted draws | NumPy, and the known precision of a weighted mean |
| Gaussian processes | The exact kernel, and exact regression calculated in NumPy |
| R-hat and effective sample size | ArviZ, and the theory for correlated sequences |
| The simulation | Reversibility, and the expected change in error with step size |
| NUTS | Exact draws of a difficult distribution, which its steps must leave unchanged |

When you add an operation, add it to `GradientTests`. When you add a distribution, add reference values and, if it can
be a prior, a test that samples it without data. If an update can draw from it, add it to `RandomDrawTests`.
