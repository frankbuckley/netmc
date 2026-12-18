# Roadmap

The aim is a library that can automate Bayesian analyses in .NET and update estimates as new data arrives. These steps
are in the proposed order.

1. **Correlated effects.** Add the zero-sum normal, LKJ and multivariate normal distributions, and a Cholesky
   factorisation with a gradient.
2. **More distributions.** Add the truncated normal, inverse-gamma, half-Cauchy, Bernoulli, negative binomial and
   Dirichlet-multinomial.
3. **Automated checks.** Add prior and posterior prediction, PSIS-LOO, rank-normalised diagnostics, simulation-based
   calibration, and export to ArviZ.
4. **Updates that last.** Done. Pareto smoothing steadies the weights, and Pareto k says when too few draws carry
   them. Then an update resamples the draws and moves each one, as
   [Chopin (2002)](https://doi.org/10.1093/biomet/89.3.539) describes. The moves choose fitted values only from the
   fit's draws, so data that needs values the fit never reached still needs a new fit.
5. **Exact Gaussian processes.**

## Performance

Measure before changing anything. Likely improvements, with the simplest first:

- Evaluate long vectors in blocks that fit in the processor's cache.
- Reuse the arrays that NUTS creates for each step. They matter most when the model itself is cheap to evaluate.
- Estimate autocorrelations with an FFT when highly correlated chains require many lags.
- Use vector instructions for the logarithms that still loop over one element at a time.
- Estimate parameter scales from gradients as well as draws, as [nutpie](https://github.com/pymc-devs/nutpie) does.
- Compile a model's graph into a single loop.
