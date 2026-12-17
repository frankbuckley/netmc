# Roadmap

The aim is a library that can automate Bayesian analyses in .NET and update estimates as new data arrives. These steps
are in the proposed order.

1. **Growth curves.** Add the beta-binomial and log-normal distributions, matrix multiplication, and the Hilbert space
   approximation to a Gaussian process (HSGP). Check a complete model against PyMC.
2. **Updating without refitting.** Let a model mark which parameters belong to a population and which to one member of
   it. Fit the population with NUTS, save the draws, and update one member's estimate from them when data arrives.
3. **Correlated effects.** Add the zero-sum normal, LKJ and multivariate normal distributions, and a Cholesky
   factorisation with a gradient.
4. **More distributions.** Add the truncated normal, inverse-gamma, half-Cauchy, Bernoulli, negative binomial and
   Dirichlet-multinomial.
5. **Automated checks.** Add prior and posterior prediction, PSIS-LOO, rank-normalised diagnostics, simulation-based
   calibration, and export to ArviZ.
6. **Exact Gaussian processes.**

## Performance

Measure before changing anything. Likely improvements, with the simplest first:

- Evaluate long vectors in blocks that fit in the processor's cache.
- Reuse the arrays that NUTS creates for each step. They matter most when the model itself is cheap to evaluate.
- Use vector instructions for the derivatives that now loop over one element at a time.
- Estimate parameter scales from gradients as well as draws, as [nutpie](https://github.com/pymc-devs/nutpie) does.
- Compile a model's graph into a single loop.
