using static NetMC.Functions;

namespace NetMC;

/// <summary>A named axis of a model, such as the groups a parameter varies over.</summary>
/// <param name="Name">What the axis represents.</param>
/// <param name="Length">The number of elements along it.</param>
public sealed record Dimension(string Name, int Length);

/// <summary>A Bayesian model: parameters with priors, and the data observed.</summary>
/// <example>
/// <code>
/// var model = new Model();
/// var mean = model.Normal("mean", 0, 10);
/// var sd = model.HalfNormal("sd", 5);
/// model.Normal("y", mean, sd, observed: y);
/// var posterior = model.Sample();
/// </code>
/// </example>
public sealed class Model
{
    private readonly HashSet<string> _names = new(StringComparer.Ordinal);
    private readonly List<TrackedVariable> _tracked = [];
    private Expr _logDensity = 0;
    private int _parameterCount;

    /// <summary>Adds a normally distributed parameter.</summary>
    public Expr Normal(string name, Expr mean, Expr sd, Dimension? dimension = null) =>
        Parameter(name, new Normal(mean, sd), dimension);

    /// <summary>Adds normally distributed data.</summary>
    public void Normal(string name, Expr mean, Expr sd, Constant observed) =>
        Observe(name, new Normal(mean, sd), observed);

    /// <summary>Adds a positive parameter with a half-normal prior.</summary>
    public Expr HalfNormal(string name, Expr scale, Dimension? dimension = null) =>
        Parameter(name, new HalfNormal(scale), dimension);

    /// <summary>Adds a positive parameter with a log-normal prior, whose median is e^meanOfLog.</summary>
    public Expr LogNormal(string name, Expr meanOfLog, Expr sdOfLog, Dimension? dimension = null) =>
        Parameter(name, new LogNormal(meanOfLog, sdOfLog), dimension);

    /// <summary>Adds a parameter between 0 and 1 with a beta prior.</summary>
    public Expr Beta(string name, Expr alpha, Expr beta, Dimension? dimension = null) =>
        Parameter(name, new Beta(alpha, beta), dimension);

    /// <summary>Adds counts of successes in a fixed number of trials.</summary>
    public void Binomial(string name, Constant trials, Expr probability, Constant observed) =>
        Observe(name, new Binomial(trials, probability), observed);

    /// <summary>
    /// Adds counts of successes whose probability varies, with a given mean, more than binomial counts allow.
    /// </summary>
    /// <param name="name">A name for the data.</param>
    /// <param name="trials">The number of trials behind each count.</param>
    /// <param name="mean">The average probability of success.</param>
    /// <param name="concentration">How closely the probabilities gather around the mean. Higher is closer.</param>
    /// <param name="observed">The counts.</param>
    public void BetaBinomial(string name, Constant trials, Expr mean, Expr concentration, Constant observed) =>
        Observe(name, new BetaBinomial(trials, mean, concentration), observed);

    /// <summary>Adds a smooth curve with a Gaussian process prior, centred on zero.</summary>
    /// <remarks>The weights it samples are recorded as "<paramref name="name"/> weights".</remarks>
    /// <param name="name">A name for the curve.</param>
    /// <param name="approximation">The inputs the curve covers, and how finely it can vary.</param>
    /// <param name="lengthScale">How far apart two inputs must be for the curve to change much between them.</param>
    /// <param name="amplitude">The prior standard deviation of the curve's height.</param>
    public GaussianProcess GaussianProcess(string name, Hsgp approximation, Expr lengthScale, Expr amplitude)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(approximation);
        ArgumentNullException.ThrowIfNull(lengthScale);
        ArgumentNullException.ThrowIfNull(amplitude);
        ArgumentOutOfRangeException.ThrowIfNotEqual(lengthScale.Length, 1);
        ArgumentOutOfRangeException.ThrowIfNotEqual(amplitude.Length, 1);

        // Sampling standard normal weights and scaling them avoids a funnel between the weights and the amplitude.
        var weights = Normal($"{name} weights", 0, 1, new Dimension("wave", approximation.Waves));
        return new GaussianProcess(approximation, approximation.WeightScales(lengthScale, amplitude) * weights);
    }

    /// <summary>Adds a parameter to estimate, with <paramref name="prior"/> as its prior distribution.</summary>
    /// <returns>The parameter, for use in the rest of the model.</returns>
    public Expr Parameter(string name, Distribution prior, Dimension? dimension = null)
    {
        ArgumentNullException.ThrowIfNull(prior);
        var length = dimension?.Length ?? prior.Length;
        ArgumentOutOfRangeException.ThrowIfLessThan(length, 1, nameof(dimension));

        if (prior.Length != 1 && prior.Length != length)
        {
            throw new ArgumentException(
                $"The prior has length {prior.Length}, but the dimension has length {length}.", nameof(prior));
        }

        var unconstrained = new ParameterExpr(_parameterCount, length);
        var (value, logJacobian) = Transform.Constrain(unconstrained, prior.Support);
        var logDensity = Sum(prior.LogDensity(value));

        if (logJacobian is not null)
        {
            logDensity += Sum(logJacobian);
        }

        AddName(name);
        _parameterCount += length;
        _logDensity += logDensity;
        _tracked.Add(new TrackedVariable(name, value));
        return value;
    }

    /// <summary>Adds data, with <paramref name="likelihood"/> as the distribution it came from.</summary>
    public void Observe(string name, Distribution likelihood, Constant observed)
    {
        ArgumentNullException.ThrowIfNull(likelihood);
        ArgumentNullException.ThrowIfNull(observed);

        if (likelihood.Length != 1 && likelihood.Length != observed.Length)
        {
            throw new ArgumentException(
                $"The distribution has length {likelihood.Length}, but there are {observed.Length} observations.",
                nameof(observed));
        }

        likelihood.CheckObserved(observed);
        var logDensity = Sum(likelihood.LogDensity(observed));
        AddName(name);
        _logDensity += logDensity;
    }

    /// <summary>Records a calculated quantity with the draws, so that it has a posterior of its own.</summary>
    /// <returns><paramref name="value"/>.</returns>
    public Expr Deterministic(string name, Expr value)
    {
        ArgumentNullException.ThrowIfNull(value);
        AddName(name);
        _tracked.Add(new TrackedVariable(name, value));
        return value;
    }

    /// <summary>
    /// The log posterior density, up to a constant, over the unconstrained parameters. Create one for each thread.
    /// </summary>
    public ILogDensity Compile() => new CompiledLogDensity(_logDensity, _parameterCount);

    /// <summary>Draws from the posterior with the No-U-Turn Sampler.</summary>
    /// <param name="draws">The draws to keep from each chain.</param>
    /// <param name="tune">The warm-up draws in which each chain adapts. They are discarded.</param>
    /// <param name="chains">The number of independent chains, which run in parallel.</param>
    /// <param name="targetAccept">
    /// The average acceptance probability to aim for. If there are divergences, raise it towards 1: the sampler
    /// then takes smaller, slower steps.
    /// </param>
    /// <param name="maxTreeDepth">The most times a trajectory can double in length.</param>
    /// <param name="seed">A seed that makes the result repeatable, or null to choose one at random.</param>
    /// <param name="cancellationToken">Stops sampling early.</param>
    public Posterior Sample(
        int draws = 1000,
        int tune = 1000,
        int chains = 4,
        double targetAccept = 0.8,
        int maxTreeDepth = 10,
        ulong? seed = null,
        CancellationToken cancellationToken = default)
    {
        if (_parameterCount == 0)
        {
            throw new InvalidOperationException("The model has no parameters to sample.");
        }

        var settings = new SamplerSettings(draws, tune, chains, targetAccept, maxTreeDepth, seed ?? RandomSource.NewSeed());
        var results = Sampler.Run(Compile, settings, cancellationToken);
        return new Posterior(_tracked, results, settings.Seed);
    }

    private void AddName(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);

        if (!_names.Add(name))
        {
            throw new ArgumentException($"The model already has a variable named '{name}'.", nameof(name));
        }
    }

    private sealed class CompiledLogDensity(Expr logDensity, int dimension) : ILogDensity
    {
        private readonly GraphEvaluator _evaluator = new(logDensity);

        public int Dimension => dimension;

        public double Evaluate(ReadOnlySpan<double> position, Span<double> gradient)
        {
            _evaluator.Forward(position);
            _evaluator.Backward(gradient);
            return _evaluator.Value(0)[0];
        }
    }
}

/// <summary>A variable whose value is kept for every draw.</summary>
internal sealed record TrackedVariable(string Name, Expr Value);
