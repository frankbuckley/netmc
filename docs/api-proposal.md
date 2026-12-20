# Proposed public API

Examples marked **Available today** run against the current library. The others illustrate proposed changes.
The [design guide](design.md) explains the implementation. The [roadmap](roadmap.md) gives the order of work.
The [migration baseline](migration-baseline.md) identifies what Axiotypic needs to reproduce. The proposed
additions below are design work for Axiotypic and use NetMC names to show how existing callers can migrate.

Keep the model explicit. A reader should be able to point to the prior, the likelihood and the quantity of interest
in ordinary C#. Keep `Model`, `Expr`, the distribution methods, `Deterministic`, `observed:` and `Sample`. Use
`Parameter` and `Observe` for the general case. The small model below is enough to exercise most of the proposal.

**Available today**

```csharp
using NetMC;

var model = new Model();
var p = model.Beta("p", 2, 2);
model.Deterministic("expected", 10 * p);
model.Binomial("successes", 10, p, observed: 3);

var fit = model.Sample(seed: 1);
Console.WriteLine(fit);
```

With a beta prior and binomial data, add the observed successes to the first shape and the failures to the
second. The first batch gives a Beta(5, 9) posterior with mean 5/14. A second batch of 7 successes in 10 trials
gives Beta(12, 12) with mean 1/2. We can check a fit, an update and a prediction against exact answers.

| Question | Proposed entry point | Result |
| --- | --- | --- |
| What does the model assume? | [`model.Describe()`](#inspect-and-compare-models) | Named terms and parameter transforms |
| What could the priors imply? | [`model.SamplePrior()`](#predict-and-simulate) | Independent prior draws |
| What have we learnt from the observations? | `model.Sample()` | A `Posterior` from NUTS |
| What is the chance that the rate exceeds a threshold? | [`fit["p"].Probability(x => x > 0.5)`](#read-and-update-a-posterior) | A probability |
| How can I inspect draws without flattening them? | [`variable.ChainValues(chain)`](#tensor-spans-for-matrices-and-draws) | A read-only view indexed by draw and element |
| What do we expect for the same trial design? | [`model.Predict(fit)`](#predict-and-simulate) | Calculated quantities by draw |
| What might a repeat experiment produce? | [`model.Simulate(fit)`](#predict-and-simulate) | Replicated observations by draw |
| What changes when new evidence arrives? | [`fit.BeginUpdate()`](#adding-evidence) | A builder for a new posterior |
| What checks should a program make? | [`fit.OriginalFit`, `fit.UpdateDiagnostics`, `fit.Summary()`](#report-diagnostics) | Separate checks on sampling, updating and estimates |
| How good is a local Gaussian approximation? | [`model.Approximate()`](#try-other-inference-methods) | A mode and curvature to compare with sampling |

## Design influences

- [PyMC](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample.html) gives us named variables,
  expressions and separate operations on a model. In C# the receiver names the model explicitly.
- [R's `mcmc`](https://search.r-project.org/CRAN/refmans/mcmc/html/metrop.html) makes the target density visible.
  Keep `Compile()` for readers who want to evaluate the target and gradient themselves.
- [Stan](https://mc-stan.org/docs/reference-manual/blocks.html) distinguishes quantities used to fit the model
  from those generated afterwards. Adding a report or a simulated outcome should leave the target unchanged.
- [McElreath's rethinking](https://github.com/rmcelreath/rethinking) makes the assumptions and the steps of
  an analysis explicit. Keep the act of simulating a new observation distinct from learning from one.

## Read and update a posterior

### One quantity

```csharp
var rate = fit["p"];
double mean = rate.Mean();
double upper = rate.Quantile(0.95);
double chance = rate.Probability(x => x > 0.5);
double twoSuccesses = rate.Expectation(x => x * x);
```

`fit["p"]` returns a `PosteriorVariable`. A scalar and a selected `PosteriorElement` offer the same operations.
The last line estimates the probability of two successes in two future trials. The trials share a rate, so
square each draw of the rate before averaging.

| Member | Contract |
| --- | --- |
| `Mean()` | The mean reported by `Summary()` |
| `Quantile(double probability)` | A finite probability in [0, 1]. The endpoints give the smallest and largest values with positive weight. |
| `Probability(Func<double, bool> test)` | Sum the normalised weights of draws that pass the test. |
| `Expectation(Func<double, double> value)` | Evaluate the function for each contributing draw and take its weighted mean. |
| `Summary()` | Return an `ElementSummary` with the mean, standard deviation, 5% and 95% quantiles and diagnostics. |

Use the same [statistical routines](../src/NetMC/Diagnostics/Statistics.cs) as the summary. With equally counted
MCMC draws, interpolate between adjacent order statistics. With importance weights, take the first value whose
cumulative weight reaches the requested probability. Use smoothed, normalised weights for estimates. Skip zero
weights **before** invoking a callback because a discarded draw can have undefined values. Reject invalid
probabilities and report the chain and draw if a callback returns a non-finite value. Reading an estimate never
resamples or advances a random stream.

### Vectors and joint draws

In [QuickStart](../samples/QuickStart/Program.cs), `rate` has eight elements. Today `groups["rate"].Summary()` would
silently select the first. Here `groups` is the posterior returned by that sample's model.

```csharp
var rates = groups["rate"];
var allGroups = rates.Summaries();
var fourth = rates[3].Summary();
var chanceHigher = groups.Probability(row => row["rate", 3] > row["rate", 0]);
var difference = groups.Expectation(row => row["rate", 3] - row["rate", 0]);

foreach (var row in groups.JointDraws())
{
    Console.WriteLine($"{row.Chain} {row.Index} {row.Weight} {row["average"]} {row["rate", 3]}");
}
```

- `Summaries()` returns one row per element in index order. `Posterior.Summary()` continues to cover all variables
  in declaration order. Scalar operations on a vector require an explicit index. An omitted index should raise
  `InvalidOperationException` with both alternatives. Indices start at zero.
- `Posterior.Draws` remains the number of draws **per chain**. `JointDraws()` returns an `IEnumerable<JointDraw>`
  in chain order, then draw order. A read-only row presents all variables at the same position so a comparison
  preserves their dependence. `Chain` and `Index` are zero-based. The index restarts at zero for each chain.
  Each row's `Weight` is normalised across **all** chains. For equal draws this is `1.0 / (Chains * (double)Draws)`.
- Enumeration includes zero-weight rows to preserve positions. `Posterior.Probability` and `Posterior.Expectation`
  take callbacks on a joint row and use the same rules as the scalar methods. Keep `Draws(i)`, `ByChain(i)` and
  `Weights()` as explicit array exports. The flattened values and weights must agree with `JointDraws()` in order.
- Use a structured key consisting of the variable name and a nullable element index. `ElementSummary.Name` stays a
  display label. A scalar called `rate[0]` and element zero of `rate` have distinct keys. Disambiguate their printed
  labels when both occur. A missing variable throws `KeyNotFoundException`, a bad index `ArgumentOutOfRangeException`.

### Adding evidence

**Available today**

```csharp
var next = new Model(fit);
var oldP = next.Deterministic("p", next.Fitted("p"));
next.Binomial("second batch", 10, oldP, observed: 7);
var updated = next.Update(seed: 1);

Console.WriteLine(updated["p"].Summary().Mean);
```

**Proposed replacement**

```csharp
var next = fit.BeginUpdate();
var oldP = next.Retain("p");
next.Binomial("second batch", 10, oldP, observed: 7);
var updated = next.Update(seed: 1);

Console.WriteLine(updated["p"].Mean());
Console.WriteLine(updated.UpdateDiagnostics);
```

`BeginUpdate()` returns an `UpdateModel`. It shares the declaration methods with `Model`, including
`GaussianProcess`, and adds `Fitted`, `Retain`, `FittedGaussianProcess` and `Update`. Its public surface excludes
`Sample` and `Compile`. Use `Fitted` to bring values across models. Reject direct references to another model's
parameters.

- `Fitted(name)` reads a value from the source row. `Retain(name)` also records that expression under its original
  name, including its dimension and any Gaussian process interval. It returns the expression so it can be used in
  the likelihood. For a different output name, use `next.Deterministic("new name", next.Fitted("p"))`.
- The output contains only new parameters, retained values and named calculations. Names must be unique within the
  new model. A new group's scalar `rate` can reuse a name from the fit. It does not append to the old vector.
  Reject an update with no outputs. `Keep` selects variables on an existing result without changing any estimate.
- Supply only the additional data. Each call starts from its source posterior and leaves that posterior unchanged.
  For a third batch start from `updated.BeginUpdate()`. Starting from `fit` again would omit the second batch.
- Preserve `Update(drawsEach: 10, seed: null, moves: 10, cancellationToken: default)`. Generate new parameters
  from their conditional priors in declaration order. Use each fitted draw once when there are no new parameters.
  Each repetition starts with the same **unsmoothed** log weight as its source draw. Add the new log likelihood
  if there are observations, then smooth and normalise for estimation. If every weight is zero, fail with a
  message identifying the impossible update.

Keep the [existing resample and move algorithm](design.md#6-an-update-reuses-the-draws). Setting `moves: 0`
retains even unreliable weights. Moving draws can improve new parameters but can only select fitted values that
the fit reached. For strong new evidence, compare with a full refit.

Here is how to use the population parameters from [QuickStart](../samples/QuickStart/Program.cs) for a ninth
group. The new log odds have a normal prior conditional on the population draw. The original eight rates stay
in `groups`. The result records only `log odds` and `rate` for the new group.

```csharp
var ninth = groups.BeginUpdate();
var logOdds = ninth.Normal("log odds", ninth.Fitted("average"), ninth.Fitted("spread"));
var newRate = ninth.Deterministic("rate", NetMC.Functions.Sigmoid(logOdds));
ninth.Binomial("successes", 20, newRate, observed: 3);
var result = ninth.Update(drawsEach: 10, seed: 1);
```

**Check.** After the second batch in the beta model, the exact mean and the probability above 1/2 are both 1/2.
In this example `updated["p"].Draws().Average()` still estimates 5/14 because only the weights changed.
Compare the new methods with explicit weighted sums, including a zero-weight row with an undefined value.
For a joint check, a variable minus itself must be zero on every contributing row.

## Tensor spans for matrices and draws

Use tensor spans when the axes matter to the calculation. A chain of vector draws and several chains of one
quantity are both rank two. **The two axes mean different things.** Keep [named dimensions](#keep-named-dimensions)
on expressions and results so a program can also identify the group, coefficient or observation an element
represents. NetMC already [references](../src/NetMC/NetMC.csproj) `System.Numerics.Tensors`.

| Proposed member | Axes in order | Storage |
| --- | --- | --- |
| `Matrix(ReadOnlyTensorSpan<double> values)` | Row, column | Copy into the matrix |
| `Matrix.AsTensorSpan()` | Row, column | Borrow a read-only view |
| `PosteriorVariable.ChainValues(int chain)` | Draw, element | Borrow one read-only chain |
| `PosteriorVariable.CopyDrawsTo(TensorSpan<double> destination)` | Chain, draw, element | Fill the caller's buffer |
| `PosteriorVariable.CopyDrawsTo(int element, TensorSpan<double> destination)` | Chain, draw | Fill one element across chains |
| `Posterior.CopyWeightsTo(TensorSpan<double> destination)` | Chain, draw | Fill normalised weights |
| `ChainDiagnostics.SplitRHat(chains)` | Chain, draw | Read one element across chains |
| `ChainDiagnostics.EffectiveSampleSize(chains)` or `EffectiveSampleSize(chains, weights)` | Chain, draw | Read matching views |
| `Constant.FromTensor(ReadOnlyTensorSpan<double> values)` | Element | Copy a vector, including a strided column |
| `logLikelihood.CopyTo(TensorSpan<double> destination)` | Chain, draw, observation | Evaluate into the caller's buffer |

### Matrices and individual chains

Start with [`Matrix`](../src/NetMC/Graph/Matrix.cs) and [`PosteriorVariable`](../src/NetMC/Posterior.cs).
Accept a non-empty rank-two matrix, including a slice or transpose. Copy values in logical row and column order
into the existing contiguous array. Changes to the source must leave the model unchanged. Return a
`ReadOnlyTensorSpan<double>` over this array from `AsTensorSpan()`. Keep `Matrix(double[,])`, `Row(int)`
and [`Dot(Matrix, Expr)`](../src/NetMC/Graph/Functions.cs) unchanged.

In [QuickStart](../samples/QuickStart/Program.cs), `groups` has four chains, 1,000 draws per chain and eight rates.

```csharp
var rates = groups["rate"];
var chain = rates.ChainValues(0);  // [1000, 8]
double fourthGroup = chain[100, 3];
```

Each chain already stores the elements of each draw together in [one array](../src/NetMC/SavedDraws.cs).
`ChainValues` returns a `ReadOnlyTensorSpan<double>` over that array. The value above must equal
`rates.ByChain(3)[0][100]`. Preserve a final axis of length one for a scalar. Keep `Draws`, `ByChain` and
`Weights` as independent array exports under the [element selection rules](#vectors-and-joint-draws).
Borrowed views are for synchronous work. Use a copy for longer-lived storage.

### Across chains

Chains occupy separate arrays. Copy all chains into a caller's destination, or select one element and copy
only that trajectory from each chain. For the fourth group, the diagnostics input has shape `[4, 1000]`.
Passing the `[1000, 8]` view above to a diagnostic would treat successive draws as different chains.
For an importance-weighted result, copy weights for the same rows, use the two-input ESS and omit R-hat.
Import `System.Numerics.Tensors` for this example.

```csharp
var buffer = new double[checked(groups.Chains * groups.Draws)];
var fourthByChain = new TensorSpan<double>(buffer, [groups.Chains, groups.Draws]);
rates.CopyDrawsTo(3, fourthByChain);

if (groups.IsWeighted)
{
    var weights = new TensorSpan<double>(new double[buffer.Length], [groups.Chains, groups.Draws]);
    groups.CopyWeightsTo(weights);
    Console.WriteLine(ChainDiagnostics.EffectiveSampleSize(fourthByChain, weights));
}
else
{
    Console.WriteLine(ChainDiagnostics.SplitRHat(fourthByChain));
    Console.WriteLine(ChainDiagnostics.EffectiveSampleSize(fourthByChain));
}
```

Add overloads of [`SplitRHat` and `EffectiveSampleSize`](../src/NetMC/Diagnostics/ChainDiagnostics.cs) taking
`ReadOnlyTensorSpan<double> chains`. The weighted ESS overload also takes `ReadOnlyTensorSpan<double> weights`
of exactly the same shape. Keep the list overloads and their statistical rules. A strided element slice of
a larger tensor can feed diagnostics directly. Rank and shape checks cannot detect every swapped axis.

`CopyWeightsTo` agrees with `Weights()` including zero weights and equal weights. Normalise over all chains
together. Every export matches [joint draws](#vectors-and-joint-draws) at the same chain and draw indices.
Use the current result's draw count after an update. Sampler statistics still describe the original fit.

### Boundaries and compatibility

- Accept read-only inputs. A [writable tensor span converts implicitly](https://learn.microsoft.com/en-us/dotnet/api/system.numerics.tensors.tensorspan-1.op_implicit)
  to a read-only one. Use writable spans for destinations. Check rank, exact lengths, index bounds and
  representable sizes before writing. Honour strides and leave padding untouched. Reject overlapping output
  positions. Never retain a caller's span.
- Keep ordinary spans for positions and gradients in `ILogDensity.Evaluate`, one-dimensional `GaussianProcess.At`
  inputs, gather indices, `ParetoSmoothing.Smooth` and flat graph and NUTS work buffers. A named factory on
  [`Constant`](../src/NetMC/Graph/Constant.cs) can gather a non-empty strided rank-one input without changing
  the overloads used by existing arrays.
- **Check.** Compile existing array, collection expression, `null` and `default` calls against both surfaces.
  Where an overload makes a previously valid call ambiguous, use a named entry point or lower the new
  [overload's priority](https://learn.microsoft.com/en-us/dotnet/csharp/language-reference/attributes/general#overloadresolutionpriority).
  Check transposed, sliced and padded views, wrong shapes and scalar axes. Use distinct lengths for each
  axis and values that identify all three indices. Verify diagnostics against the list overloads, including
  short chains and unequal weights. Measure copies and allocations in Release before making performance claims.

## Predict and simulate

For ten trials, `10 * p` is the expected number of successes at a given rate. A repeat experiment also varies
because each trial can succeed or fail. Keep the two operations separate, following
[`link` and `sim` in rethinking](https://github.com/rmcelreath/rethinking#posterior-prediction).

### Repeat the original experiment

```csharp
var prior = model.SamplePrior(draws: 1000, seed: 2);
var before = model.Simulate(prior, seed: 3);
var expected = model.Predict(fit);
var repeated = model.Simulate(fit, seed: 4);

Console.WriteLine(before["successes"].Summary());
Console.WriteLine(expected["expected"].Summary());
Console.WriteLine(repeated["successes"].Summary());
```

- `SamplePrior` draws parameters in dependency order and evaluates named calculations. It ignores the likelihood.
  It returns `PriorDraws` with one sequence of independent draws, without warm-up or NUTS. Calling `Sample()`
  on a model without observations remains a useful way to test the sampler against a known prior.
- `Predict(source)` evaluates the named deterministic quantities. A prediction at the original inputs must agree
  draw for draw with the corresponding stored values. A quantity already present can be read directly from the fit.
- `Simulate(source, seed, cancellationToken)` draws one replicate per observed element per source row. Use the
  original name, shape and distribution, including the observation count when the likelihood parameters are scalar.
  Keep the observed values untouched. Share parameters across the observations of one replicate.
- Both take prior or posterior draws. Bind required parameters on their natural scales by name, shape and axis.
  Validate the bindings before evaluation. Report a missing or incompatible input by name. Never silently draw a
  missing fitted parameter from its prior. Matching names alone cannot establish that two models have the same meaning.

Return `Predictions` with the same named access, weighted estimates and joint rows as the source. Preserve chain and
draw indices, row weights and the source of the estimates. Reuse the [tensor views and copies](#tensor-spans-for-matrices-and-draws)
for each predicted variable. A simulated outcome has one element per replicated observation, including a
singleton for a single count. Predictions supply no new evidence. Keep them separate
from `Posterior` so a simulated experiment cannot accidentally become the starting point for an update.

### Change the experiment

A saved posterior contains draws. The caller supplies the new trial count and the rule for generating observations.
For example, after the second batch we might plan 20 trials.

```csharp
var future = updated.BeginPrediction();
var probability = future.Fitted("p");
future.Deterministic("expected", 20 * probability);
future.Outcome("successes", new Binomial(20, probability));

var means = future.Predict();
var counts = future.Simulate(seed: 5);
```

A `PredictionModel` accepts `Fitted`, `FittedGaussianProcess`, `Deterministic` and `Outcome`. An outcome describes
what to generate. Its shape comes from the distribution or an explicit dimension when one distribution is repeated.
This is the new-data form of `Predict` and `Simulate`. Pass the new predictors to a C# helper that builds the
expressions. This keeps data typed and avoids mutating the fitted model or supplying dummy observations.
To predict for a new group, first add its unknown effect with an update without observations.

### What a distribution needs

Retain the observation name, distribution, shape and elementwise log density in [`Observe`](../src/NetMC/Model.cs).
The sampler still uses the sum. This one change supports replication, inspection and pointwise checks. A fit file
need not contain the observations or the graph.

Keep the existing [`Distribution` contract](../src/NetMC/Distributions/Distribution.cs) sufficient for fitting.
Add an optional public interface for prior draws, new parameters in updates and simulated outcomes. It should declare the
parameter expressions it needs and receive their evaluated values, a seeded random source and an output span.
Keep graph evaluation inside NetMC. A density-only distribution remains usable for scoring. Fail an unsupported
draw request up front with the variable and distribution names. Implement binomial and beta-binomial generators
for the existing samples. Discrete outcomes can be simulated even though NUTS requires continuous parameters.

Reserve separate random streams for prior draws, fitting, updates and simulation. Repeating a call with the same
seed, inputs, settings and numerical environment should reproduce it. A predictive check must leave the next
update unchanged. Long-running calls accept a cancellation token and return no partial result on cancellation.

**Check.** For Beta(12, 12), the variance of the rate is 0.01. Over 20 future trials the expected count has
mean 10 and variance 4. The simulated count has mean 10 and variance 8.8. Conditional variation in the trials
adds `20 * E[p * (1 - p)] = 20 * (0.25 - 0.01) = 4.8` to the variance of the expected count.
Compare both with those answers and check every simulated count is an integer from 0 to 20. In
[GrowthCurve](../samples/GrowthCurve/Program.cs), show both intervals at each age using the same fitted curve
and the fitted beta-binomial concentration.

## Keep named dimensions

Keep [`Dimension(string Name, int Length)`](../src/NetMC/Model.cs). Today the graph uses its length. Give
expressions and posterior variables an optional `Dimension` so the name also reaches results, files and updates.
Start with one axis per vector, following the use of
[dimensions in PyMC](https://www.pymc.io/projects/docs/en/stable/learn/core_notebooks/dims_module.html)
to label results. Make arithmetic rules explicit.

```csharp
var survey = new Model();
var city = new Dimension("city", 2);
var visit = new Dimension("visit", 3);
var effect = survey.Normal("effect", 0, 1, city);
var offset = effect.Gather([0, 1, 0], visit);
survey.Normal("score", offset, 1, observed: new double[] { 0.2, 1.0, 0.4 });
```

| Operation | Axis of the result |
| --- | --- |
| Scalar with vector, or an elementwise transform | Keep the vector's axis. |
| Two named vectors | Require matching names and lengths. Order stays positional. |
| Named vector with an unnamed array | Allow equal lengths and keep the name. |
| `effect[0]` or `Sum(effect)` | A scalar. |
| `effect[indices]` | An unnamed result in index order. The indices may repeat. |
| `effect.Gather(indices, visit)` | A vector on the supplied axis. Check index bounds and require one index per visit. |

Require a positive length and a nonblank name. A named axis has one length within a model. A named vector of
length one retains its identity. Select its only element to broadcast it as a scalar. Keep existing length-one
broadcasting for unnamed values. Reject a city-by-year pairing even when both have two entries. Use an explicit
gather to map one to the other. An axis name cannot detect a permutation within a single axis.

**Check.** Verify that the first and third scores use the same city effect and that their gradients add.
Round-trip the axis through `Deterministic`, `Keep`, `Save`, `Load`, `Fitted` and `Retain`. Include a singleton
axis, different names of equal length and an older file without axis names.

## Report diagnostics

A program needs to know **which draws a check describes**. In the
[ninth-group example](../README.md#updating-without-fitting-again) a chain of 1,000 fitted draws can yield
10,000 updated draws. The 1,000 NUTS trajectories still describe the fit. Pairing the first 1,000 updated
rows with them would give a misleading result.

| Source | Proposed members | Meaning |
| --- | --- | --- |
| `posterior.OriginalFit` | `Chains`, `Draws`, `Divergences`, `Statistics(chain)`, `MaxTreeDepthHits` | The original NUTS run, even after several updates |
| `posterior.UpdateDiagnostics` | `Method`, `InputDraws`, `OutputDraws`, `WeightCheck`, `Moves`, `RefitRecommended` | Latest update only, absent on the initial fit. Draw counts are per chain. |
| `posterior.Summary()` | Mean, standard deviation, quantiles, effective sample size (ESS), Monte Carlo standard error and convergence checks | One row per element of the current result |

```csharp
if (updated.OriginalFit.Divergences > 0)
    Console.WriteLine("Review the original fit.");

if (updated.UpdateDiagnostics is { RefitRecommended: true })
    Console.WriteLine("Fit again with all the data.");

foreach (var estimate in updated.Summary())
    Console.WriteLine($"{estimate.Name} {estimate.Mean} {estimate.MeanStandardError}");
```

### What happened to the weights?

- `Method` distinguishes adding quantities without data, weighting draws and resampling followed by moves.
  `Moves` counts moves actually performed per draw. Expose the reason if moves were needed but unavailable.
- `WeightCheck` records the Pareto k, the threshold for the total number of draws across chains and whether the
  weights passed. Use [`ParetoSmoothing.Threshold`](../src/NetMC/Sampling/ParetoSmoothing.cs) for both the
  programmatic check and printed warning. A result with no weights to assess has no check.
- If the check fails and the draws stay weighted, recommend a refit. After successful moves, retain the failed
  **pre-move** check to explain the decision. The returned draws count equally and their current `ParetoK`
  remains undefined. Inspect their effective sample sizes and agreement between chains.
- A passing check says little about the precision of a particular estimate. Display ESS and Monte Carlo error
  alongside the estimate. If the fit missed values favoured by the new data, a full refit may still be needed.

### What did the chains learn?

Keep the current [split R-hat and mean ESS](../src/NetMC/Diagnostics/ChainDiagnostics.cs) available by name.
On ordinary MCMC fits add `RankRHat`, the larger of the rank-normalised split and folded split estimates, plus
`BulkEss` and `TailEss`, following [Vehtari et al. (2021)](https://doi.org/10.1214/20-BA1221).
Label the method in the printed table. Keep the existing `RHat` member's meaning during migration.

Compute `MeanStandardError` as the standard deviation divided by the square root of the ESS for the **mean**
when both are defined and the ESS is positive. Record the configured tree depth limit with a fit so that
`MaxTreeDepthHits` can count trajectories reaching that limit. Leave this count unavailable for older files.
Weighted estimates use the existing ESS that accounts for weights and serial correlation. Omit R-hat and the
ordinary bulk and tail checks for weighted draws. For moved draws keep the current split checks labelled as such.
Treat unavailable checks as missing in new records. Preserve `NaN` for existing numeric members. A missing
diagnostic must never appear as zero divergences or successful convergence.

**Check.** Compare the rank diagnostics against Stan or ArviZ on fixed chains with different scales, heavy tails,
ties and constants. Test both sides of the Pareto threshold, including a failed check with no new parameters,
disabled moves, successful moves and a later update. Use [simulation-based calibration](https://arxiv.org/abs/1804.06788)
to check a complete workflow by repeatedly drawing parameters, simulating data, fitting and checking the ranks
of the generating values among posterior draws. Allow for autocorrelation when constructing the rank check.

## Inspect and compare models

Inspect the beta model, then compare predictions for the three visits in the [survey](#keep-named-dimensions).

```csharp
var description = model.Describe();
Console.WriteLine(description);
var surveyFit = survey.Sample(seed: 1);
var logLikelihood = survey.LogLikelihood(surveyFit, "score");
var leaveOneVisitOut = logLikelihood.Loo();
```

- `Describe()` returns a structured description with a printable form. Show each declaration's role, name,
  distribution or expression, dependencies, support and dimension. For parameters include the transform, offset
  and length in the position vector used by [`Compile()`](../src/NetMC/Sampling/ILogDensity.cs). In the beta example,
  position zero holds the log odds of `p`. The calculated expectation and the observations take no positions.
  Show observation counts and shapes by default, leaving out observed values.
- `LogLikelihood(source, name)` evaluates each observation's log probability on demand in chain, draw and
  observation order. Include normalising constants. Exclude priors and transform Jacobians. A binomial count
  is one observation even when it represents many trials. Document the memory cost and allow callers to request
  one likelihood at a time. Provide [`CopyTo`](#tensor-spans-for-matrices-and-draws) with that first release.
  For the survey, `destination[c, d, 2]` holds the log probability density of the third score at draw `d` of
  chain `c`. Check the shape before evaluation. A dense export costs eight bytes per chain, draw and observation
  combination. Keep draw weights separate so each entry is the model's log likelihood for that observation.
- `Loo()` estimates out-of-sample predictive accuracy with [PSIS-LOO](https://doi.org/10.1007/s11222-016-9696-4).
  Return the total and pointwise expected log predictive densities, uncertainty and a Pareto k per held-out unit.
  These k values assess different weights from those in an update. Start with original MCMC fits and reject
  unsupported sources explicitly. For repeated measurements, leaving out a visit answers a different question
  from leaving out a child. Require explicit grouping to hold out a child.
- Follow the [ArviZ schema](https://python.arviz.org/en/stable/schema/schema.html) for export. Preserve chain,
  draw, variable and axis identities. Attach sampler statistics only to the original rows. Until an export can
  represent weights faithfully, reject weighted exports. Keep NetMC save files as the format for later updates.

**Check.** At each fitted `p`, the only pointwise term in the first example is the log probability of 3 successes
in 10 trials. Check the sum on a vector model against its likelihood alone. For a small multi-observation
beta-binomial experiment, compare leave-one-out predictions with the exact answer obtained by refitting after
omitting each count. Check that `Describe()` agrees with the dimension and gradient ordering of the compiled target.

## Extend the models

Use `Parameter(name, prior, dimension)` and `Observe(name, likelihood, observed)` as the common path for each new
distribution. Add convenience methods when they make examples clearer. Document the support, units and
parameterisation. For instance, NetMC's beta-binomial uses mean and concentration. The corresponding beta shapes
are `mean * concentration` and `(1 - mean) * concentration`.

Correlated effects need more than a longer vector. Distinguish the event being drawn, such as a vector of slopes,
from the groups over which that event is repeated. Specify the number of unconstrained coordinates and the
Jacobian before adding constrained vectors and [LKJ correlation matrices](https://doi.org/10.1016/j.jmva.2009.04.008).
Keep `GaussianProcess.At` as the way to evaluate a curve. Make the choice of exact covariance or
[`Hsgp` approximation](../src/NetMC/GaussianProcess.cs) explicit.

**Check.** Apply the [distribution and gradient tests](design.md#how-it-is-tested) to each addition. Check
covariance and zero-sum constraints on simulated draws and compare exact Gaussian process predictions with
small analytic examples. Test the approximation against the same examples.

## Try other inference methods

`model.Approximate()` would return a `QuadraticApproximation`. Find a mode of the unconstrained log density
including its Jacobian, then use the inverse negative Hessian there as the covariance of a local Gaussian.
See [Tierney and Kadane (1986)](https://doi.org/10.1080/01621459.1986.10478240) for Laplace approximations and
[Stan's Laplace sampler](https://mc-stan.org/cmdstanr/reference/model-method-laplace.html) for the scale convention.

Expose optimiser status, mode and curvature. Report failure if optimisation fails or the negative Hessian is
not positive definite. On success, `approximation.Sample(draws: 1000, seed: 1)` produces independent approximate
draws transformed back to the variables' natural scales. Support summaries and prediction, label the approximation
and omit MCMC diagnostics. Keep `Model.Sample()` as the explicit route to NUTS.

**Check.** Recover the analytic mean and covariance of a normal posterior. Compare quantiles on a skewed beta
posterior and show the error a local approximation can make. Include a case where the curvature is singular.

## Migration and saved files

1. Add the estimate methods, `Summaries()`, explicit indexing, `JointDraws()` and `BeginUpdate()` alongside the
   current calls. Update the samples first. Keep `new Model(fit)` working during the transition.
2. Replace optional element arguments with separate parameterless and indexed overloads in a breaking release.
   Preserve explicit calls such as `Summary(0)`. Recompile clients so calls that omitted the old optional
   argument no longer pass a compiler-supplied zero. Announce the new vector and axis checks together.
3. Move existing `Statistics(chain)` and `Divergences` access towards `OriginalFit`. Keep forwarding members while
   callers migrate. Never change the source of an existing statistic silently.
4. Extend [saved draws](../src/NetMC/SavedDraws.cs) to preserve axes and diagnostic provenance. Read version 1
   with unnamed axes. Reconstruct only facts present in the file. An old moved result cannot reveal its pre-move
   Pareto k. Represent unavailable history explicitly. Bump the file version when an older reader would give a
   misleading result. Preserve seeds, update counts, raw log weights, moves and Gaussian process intervals.

Round-trip original, weighted and moved results. Check the next seeded update against the same update made without
saving. Keep the [README](../README.md) and runnable samples on the released API until each change lands.
