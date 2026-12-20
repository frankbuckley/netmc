# NetMC migration baseline

Keep NetMC runnable while development moves to [Axiotypic](https://github.com/axiotypic/axiotypic-dotnet).
The [roadmap](roadmap.md#migration-to-axiotypic) gives the conditions for switching. The first comparison
is a Gaussian density and its gradient. A successful comparison covers only that calculation.

## Reproduce the baseline

The library and three sample programs are from revision
`5859ac41f027f04081db76aabda1aac4aa32887555ee343d5b816071c159c9ca`. The migration tests and saved
examples accompany this document. Use this branch to run them. The library code is unchanged.
The recording used SDK 11.0.101 under [global.json](../global.json), Windows x64 and 16 logical processors.
All data are synthetic.

```powershell
dotnet build NetMC.slnx -c Release
dotnet test --solution NetMC.slnx -c Release --no-build
dotnet test --solution NetMC.slnx -c Release --no-build -- --filter-class NetMC.Tests.MigrationTests
foreach ($sample in 'QuickStart', 'GrowthCurve', 'Updating') {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    dotnet "samples/$sample/bin/Release/net11.0/$sample.dll"
    $timer.Elapsed
}
```

Each initial fit uses seed 1, four chains, 1,000 warm-up iterations and 1,000 retained draws per chain.
The samples print central 90% intervals. The table records one Release run per program, including process
startup. Use repeated measurements on the same machine for performance comparisons. Use the analytic
checks below for correctness across different generators.

| Program and synthetic inputs | Settings | Reference output | Elapsed |
| --- | --- | --- | ---: |
| [QuickStart](../samples/QuickStart/Program.cs), eight groups | Target acceptance 0.95 | Average −0.2389, spread 0.6411, first rate 0.3521, first rate ESS 2,838, zero divergences | 0.576 s |
| [GrowthCurve](../samples/GrowthCurve/Program.cs), age grid | Target acceptance 0.97 | At 60 months 25.3 [23.6, 27.0], minimum ESS 2,984, maximum R-hat 1.001, zero divergences | 6.432 s |
| [Updating](../samples/Updating/Program.cs), 60 children and a new child | Target acceptance 0.9, 10 draws per fitted draw, update seed 1, refit seed 2 | After three tests 30.8 [28.5, 32.9], ESS 9,609, Pareto k −0.48. Refit 30.8 [28.3, 33.0] | 1.829 s |

The three-test update itself took 18 ms. Each row of the Updating sample starts from the population fit.
The [migration tests](../test/NetMC.Tests/MigrationTests.cs) separately check two **successive** updates.

## Analytic checks

- **Gaussian regression.** Use rows `[1, −1]`, `[1, 0]`, `[1, 1]` and observations `[1, 4, 4]`. The errors and
  both coefficients are independent standard normals. For intercept a and slope b the joint log density is
  `−2.5 log(2π) − (33 − 18a − 6b + 4a² + 3b²)/2`. Its gradient is `[9 − 4a, 3 − 3b]`.
  Check the origin, `[1, 2]`, `[−1, 0.5]` and the posterior mean `[9/4, 1]` to 12 decimal places.
  The posterior covariance is diagonal with entries 1/4 and 1/3. At x = 2 the fitted mean is 17/4
  with variance 19/12. A new observation has variance 31/12.
- **Two batches.** Start at Beta(2, 2) with the same initial fit sizes, target acceptance 0.8.
  Observe 3 successes out of 10, then 7 out of 10, with seed 1 and moves disabled.
  The exact distributions are Beta(5, 9) and Beta(12, 12). Check the means 5/14 and 1/2 within 0.02
  and the final standard deviation 0.1 within 0.01. The isolated test took 0.741 s including runner
  overhead. It checks identical draws and weights after saving, keeping only p and reloading between batches.
  For every pair of draws the difference of raw log weights must match the difference of accumulated
  binomial log likelihoods. Smoothing belongs to estimation.

## Frozen format 1 files

Run `dotnet fsi --warnaserror+ --exec test/NetMC.Tests/Migration/generate.fsx` after the Release build.
The [generator](../test/NetMC.Tests/Migration/generate.fsx) writes a fresh temporary directory and prints
its path. The tests read the checked-in examples directly. Never regenerate them as part of a reader test.
These small files exercise storage and diagnostics. Use the larger tests above to assess posterior accuracy.

| File | Expected contents |
| --- | --- |
| [original](../test/NetMC.Tests/Migration/original.json) | Beta(2, 2), p and twice p, two chains of 32 draws after 100 warm-up steps, seed 1 |
| [weighted](../test/NetMC.Tests/Migration/weighted.json) | One batch of 3/10, raw log weights and both variables, no moves |
| [trimmed](../test/NetMC.Tests/Migration/trimmed.json) | Same probabilities, weights and original sampler statistics, only p retained |
| [moved](../test/NetMC.Tests/Migration/moved.json) | From the original fit, add an independent standard normal level and observe 2.5 with standard deviation 0.001. Ten moves leave the chains apart |
| [moved-256](../test/NetMC.Tests/Migration/moved-256.json) | Same data and seed, 256 moves. Chain means approximately 2.50012 and 2.50015 |

The ten-move file has chain means around 2.4763 and 2.5028. Its split R-hat exceeds 1.1 despite equal
weights. An importer must retain the chains and report the warning. Sampler statistics refer to the
original fit. Preserve seed, update and move counts, raw weights, variable order and curve intervals.
Continue the trimmed case with 7/10 and compare with the untrimmed continuation. Require explicit selection
of a new stream scheme for Axiotypic updates. Keep the original executable and files for legacy replay.

## Behaviour to account for before switching

| NetMC surface | Planned Axiotypic responsibility | Existing checks |
| --- | --- | --- |
| `Model`, `Dimension`, `Constant`, `Expr`, `Functions`, `Matrix`, indexing and `Deterministic` | Bayesian graph with named dimensions and borrowed tensor views | [Construction](../test/NetMC.Tests/ModelTests.cs), [derivatives](../test/NetMC.Tests/GradientTests.cs) |
| Normal, HalfNormal, LogNormal, Beta, Binomial, BetaBinomial, custom `Distribution`, `Parameter`, `Observe` | Differentiable distributions, support transforms and Jacobians | [References](../test/NetMC.Tests/ReferenceValueTests.cs), [draws](../test/NetMC.Tests/RandomDrawTests.cs), [gradients](../test/NetMC.Tests/GradientTests.cs) |
| `Compile`, `ILogDensity.Evaluate`, `Sample`, `DrawStatistics` | Target, warm-up, NUTS and chain execution | [NUTS](../test/NetMC.Tests/NutsTests.cs), [sampling](../test/NetMC.Tests/SamplingTests.cs), [Gaussian case](../test/NetMC.Tests/MigrationTests.cs) |
| `Posterior`, variables, draws by chain, weights, summaries, statistics and diagnostics | Joint draws, labelled exports, effective sample size and split R-hat | [Chains](../test/NetMC.Tests/ChainDiagnosticsTests.cs), [statistics](../test/NetMC.Tests/StatisticsTests.cs), [sampling](../test/NetMC.Tests/SamplingTests.cs) |
| `Save`, `Load`, `Keep`, paths and streams | Explicit format 1 importer and a separate versioned writer | [Reader validation](../test/NetMC.Tests/SavedDrawsTests.cs), [frozen files](../test/NetMC.Tests/MigrationTests.cs) |
| `Model(fitted)`, `Fitted`, `Update`, `ParetoSmoothing`, `SmoothedWeights` | Weighted updates, smoothing and resampling with moves | [Updates](../test/NetMC.Tests/UpdateTests.cs), [smoothing](../test/NetMC.Tests/ParetoSmoothingTests.cs), [moves](../test/NetMC.Tests/ResampleMoveTests.cs) |
| `Hsgp`, `GaussianProcess`, `At`, `FittedGaussianProcess` | Curve approximation and reconstruction from saved coefficients | [Gaussian processes](../test/NetMC.Tests/GaussianProcessTests.cs), [Updating](../samples/Updating/Program.cs) |

The [API proposal](api-proposal.md) also covers future capabilities. They do not define parity.
Keep NetMC source, tests, samples and saved files here under the [repository licence](../LICENSE).
The first Axiotypic work uses independent calculations and its own numerical primitives. Review permission
for each class of material before any direct reuse. No package or licence changes are part of this baseline.
