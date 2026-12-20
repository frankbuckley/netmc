# Roadmap

NetMC aims to teach MCMC and help .NET programs automate Bayesian analyses as new data arrives. Keep the model
readable in C#. First make it harder to misread a fit, then make it easier to check what the model predicts.

## Already available

The [design guide](design.md) describes the expression graph, automatic differentiation, NUTS, approximate Gaussian
processes and diagnostics. You can save a fit, keep selected variables and [update it](design.md#6-an-update-reuses-the-draws)
without the original model. [Pareto smoothing](https://jmlr.org/papers/v25/19-556.html) steadies the weights.
When the weights are unreliable and there are new parameters, NetMC can
[resample and move](https://doi.org/10.1093/biomet/89.3.539) the draws. A new fit may still be necessary if the old
draws miss values favoured by the new data.

## Migration to Axiotypic

NetMC remains the runnable reference. Development has started on a separate branch of
[Axiotypic](https://github.com/axiotypic/axiotypic-dotnet). The proposed schedule lives in
`docs/statistical-modelling-plan.md` in that repository. Its Numerics family would supply the shared design
and frequentist regression packages. The Bayesian family would have its own releases.

One design goal for Axiotypic is to make F# a first-class language for probabilistic modelling. The
builder and formula APIs should work in both C# and F#. An optional F# Bayesian computation expression
would compose priors and likelihoods over the same computational graph and inference engine.

1. **Maintain the [migration baseline](migration-baseline.md).** It records sample results, the Gaussian
   target, successive updates, five frozen format 1 files and the tests for each area. Keep fixing
   correctness defects here during the transition. Preserve the original examples for future readers.
2. **Check reuse before copying material.** NetMC uses the [GNU AGPL v3](../LICENSE). Axiotypic declares
   [MIT](https://github.com/axiotypic/axiotypic-dotnet/blob/main/LICENSE). Record permission for the intended
   use of source, tests, samples and fixtures. Work on independently derived checks can proceed in parallel.
3. **Compare implementations.** Start with density values and gradients, then check the sampler, summaries,
   curves, file import and updates against [known answers](design.md#how-it-is-tested). Use the Gaussian
   design shared with regression for the first Bayesian preview. Keep NetMC available for exact legacy
   replay. A new generator needs its own versioned stream rules and a documented choice when continuing
   an imported fit.
4. **Switch after verification.** Run all three samples from the published packages, verify a second update after
   loading a file and publish a guide mapping old calls to their replacements. Leave unsupported workflows
   usable here until their checks pass. Decide separately whether to archive this repository.

## Proposed order

The [API proposal](api-proposal.md) describes the calls, how existing programs can migrate and how to check each
step. Use this order for new Bayesian features in Axiotypic. The migration baseline is the behaviour already
available in NetMC. Future features can ship after the switch.

1. **[Read and update a posterior](api-proposal.md#read-and-update-a-posterior).** Make means, probabilities,
   quantiles and custom estimates use the weights. Read several variables from the same draw. Make callers choose
   a vector element or ask for all of them. Give updates their own entry point and an explicit way to retain fitted
   values. Check a sequence of updates against the exact beta posterior. Start the
   [tensor API](api-proposal.md#tensor-spans-for-matrices-and-draws) with matrix inputs, matrix views and
   a read-only view of the draws and elements in one chain.
2. **[Predict and simulate](api-proposal.md#predict-and-simulate).** Draw from the prior, calculate expected
   outcomes and simulate observations before and after fitting. Start with the distributions in the samples.
   Reuse per-chain views for predictions. Support strided columns as constants when passing new predictors.
   Show intervals for both an expected score and an individual score in [GrowthCurve](../samples/GrowthCurve/Program.cs).
3. **[Keep named dimensions](api-proposal.md#keep-named-dimensions).** Carry a named axis through expressions,
   summaries, files and updates. Detect accidental pairings of unrelated vectors of equal length. Test the round trip
   from a group parameter to saved draws and back.
4. **[Report diagnostics](api-proposal.md#report-diagnostics).** Separate checks on the original fit, the latest
   update and each estimate. Add rank-normalised R-hat, bulk and tail effective sample sizes and Monte Carlo
   standard errors. Add [chain-by-draw inputs](api-proposal.md#across-chains) and caller-provided buffers
   for exporting draws and weights. Check against reference draws. Use prior simulation for simulation-based calibration.
5. **[Inspect and compare models](api-proposal.md#inspect-and-compare-models).** Explain how parameters map to
   the sampler's coordinates. Expose pointwise log likelihoods, add PSIS-LOO and export draws and checks to ArviZ.
   Include a chain-by-draw-by-observation export with the first pointwise likelihood API. Compare leave-one-out
   estimates with explicit refits on a small model.
6. **[Extend the models](api-proposal.md#extend-the-models).** Add the truncated normal, inverse-gamma, half-Cauchy,
   Bernoulli, negative binomial and Dirichlet-multinomial. Support correlated effects with zero-sum normal, LKJ and
   multivariate normal distributions and a differentiable Cholesky factorisation. Add exact Gaussian processes
   alongside the current approximation.
7. **[Try other inference methods](api-proposal.md#try-other-inference-methods).** Start with a quadratic
   approximation to the posterior. Compare it with an exact Gaussian answer and show where it struggles on a skewed
   posterior. Keep sampling with NUTS as the default.

## Performance

Measure before and after each change in a Release build. Start with the simpler ideas.

- Evaluate long vectors in blocks that fit in the processor's cache.
- Reuse the arrays that NUTS creates for each step. They matter most when the model itself is cheap to evaluate.
- Estimate autocorrelations with an FFT when highly correlated chains require many lags.
- Use vector instructions for the logarithms that still loop over one element at a time.
- Estimate parameter scales from gradients as well as draws, as [nutpie](https://github.com/pymc-devs/nutpie) does.
- Compile a model's graph into a single loop.
