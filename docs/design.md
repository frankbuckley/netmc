# Design

This guide follows a model from its definition to its draws. Read the code in the same order.

## 1. A model records a graph

`model.Normal("mean", 0, 10)` returns an [`Expr`](../src/NetMC/Graph/Expr.cs), not a number. Arithmetic on expressions
creates more expressions, so a model becomes a graph that ends in one number: the log of the prior times the
likelihood.

Expressions are scalars or vectors. A scalar broadcasts against a vector, and `effect[group]` gives each observation
the value of its group.

An unknown smooth curve is an expression too. [`Hsgp`](../src/NetMC/GaussianProcess.cs) approximates a Gaussian process
by a weighted sum of fixed sine waves. The sampler sees only the weights, and each weight's prior says how much the
curve can wiggle at that frequency.

## 2. Every parameter gets an unbounded scale

NUTS moves through all real numbers, but a standard deviation must be positive and a probability cannot exceed 1. The
sampler therefore works with the logarithm of one and the logit of the other.
[`Transform`](../src/NetMC/Distributions/Transform.cs) converts between the scales. It adds the log Jacobian to the
density to correct for the change.

## 3. One backward pass gives the gradient

NUTS needs the gradient of the log density at every step.
[`GraphEvaluator`](../src/NetMC/Graph/GraphEvaluator.cs) calculates the graph forwards, then applies the chain rule
backwards from the result. That gives the derivative for every parameter in one pass.

[`Operations.cs`](../src/NetMC/Graph/Operations.cs) holds the only derivatives in the library. A distribution is
written as a formula, so it needs no derivative of its own.

## 4. NUTS explores the posterior

[`Nuts`](../src/NetMC/Sampling/Nuts.cs) simulates a particle moving over the log density and stops when its path starts
to turn back. It knows nothing about models. Anything that implements
[`ILogDensity`](../src/NetMC/Sampling/ILogDensity.cs) can be sampled.

[`Adaptation.cs`](../src/NetMC/Sampling/Adaptation.cs) tunes it during warm-up, using Stan's schedule. It estimates each
parameter's scale and sets the step size. [`Sampler`](../src/NetMC/Sampling/Sampler.cs) runs the chains in parallel.

## 5. Diagnostics say whether to trust the draws

Check three things in the results:

- **Divergences** should be zero. If not, raise `targetAccept` or rewrite the model.
- **R-hat** compares chains that started in different places. It should be below about 1.01.
- **Effective sample size** says how many independent draws the sample is worth. Aim for at least 400.

## 6. An update reuses the draws

When data arrives about one more member of a population, the fit already holds most of the answer. `new Model(fit)`
starts a model from it. In that model, `Fitted("spread")` stands for a value the fit estimated, and a parameter is new:
one the fit did not have, such as the level of a child who joined later. The expressions of the fitted model belong to
that model, so the new one rejects them.

[`Reweighting`](../src/NetMC/Sampling/Reweighting.cs) then goes through the fit's draws. For each one it draws the new
parameters from their priors, and gives the result a weight: the probability of the new data. This is importance
sampling. It needs no gradient and no warm-up, so it takes milliseconds.

The new parameters must be independent of the fit's draws. Each update therefore takes random numbers that neither the
fit nor an earlier update used, even when they all have the same seed.

The weights carry the new information, so every estimate in [`Posterior`](../src/NetMC/Posterior.cs) allows for them.
They also change what the population values mean: a weighted draw of the spread has learned from the new member too.

An update is exact as the number of draws grows. With the draws you have, check the effective sample size. It falls
as the new data rules out more draws, and a low value means that a few draws carry most of the weight. Fit again when
that happens.

`Save` and `Load` keep draws in a JSON file between the fit and the update. `Keep` drops the variables that an update
does not need.

A fitted curve is the weights of its sine waves, and the weights mean nothing without the interval that the waves
span. The draws keep the interval with the weights, in memory and in the file. `FittedGaussianProcess` then gives a
later model the fit's own curve, and no program has to state the interval twice.

## How it is tested

A faulty sampler usually still produces plausible numbers, so the tests compare it with known answers:

| What | Compared with |
| --- | --- |
| Derivatives | Finite differences |
| Densities and special functions | SciPy and Python's `math` module |
| Posteriors | Exact answers, for models that have them |
| Random draws from a distribution | SciPy's quantiles |
| Updates | Exact answers, and a fit that includes the new data |
| Estimates from weighted draws | NumPy, and the known precision of a weighted mean |
| Gaussian processes | The exact kernel, and exact regression calculated in NumPy |
| R-hat and effective sample size | ArviZ, and the theory for correlated sequences |
| The simulation | Reversibility, and the expected change in error with step size |
| NUTS | Exact draws of a difficult distribution, which its steps must leave unchanged |

When you add an operation, add it to `GradientTests`. When you add a distribution, add reference values and, if it can
be a prior, a test that samples it without data. If an update can draw from it, add it to `RandomDrawTests`.
