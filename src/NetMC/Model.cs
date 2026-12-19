using static NetMC.Functions;

namespace NetMC;

/// <summary>A named axis of a model, such as the groups a parameter varies over.</summary>
/// <param name="Name">What the axis represents.</param>
/// <param name="Length">The number of elements along it.</param>
public sealed record Dimension(string Name, int Length);

/// <summary>A Bayesian model with priors for its parameters and distributions for the observed data.</summary>
/// <remarks>Use unique, nonblank variable names without control characters.</remarks>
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
    private readonly Posterior? _fitted;
    private readonly List<FittedInput> _fittedInputs = [];
    private readonly List<NewParameter> _newParameters = [];

    // The parameters and fitted values that this model made. An evaluator finds each by its place among them.
    private readonly HashSet<Expr> _inputs = new(ReferenceEqualityComparer.Instance);

    // For a fit, the log posterior density. For an update, the log likelihood of the new data, which weighs each draw.
    private Expr _logDensity = 0;

    // For an update, the log prior density of the new parameters on their unbounded scale, given the fitted values.
    private Expr _logPrior = 0;
    private int _parameterCount;
    private int _fittedLength;
    private bool _hasData;

    /// <summary>Creates a model to fit with <see cref="Sample"/>.</summary>
    public Model()
    {
    }

    /// <summary>
    /// Creates a model that adds parameters or data to one already fitted, for <see cref="Update"/>.
    /// </summary>
    /// <remarks>
    /// Describe only what is new. <see cref="Fitted"/> gives the values that the fit estimated. A parameter added here
    /// is one the fit did not have, such as the level of a new member of a group.
    /// </remarks>
    /// <param name="fitted">The draws of the fitted model, from <see cref="Sample"/> or <see cref="Posterior.Load(string)"/>.</param>
    /// <example>
    /// <code>
    /// var member = new Model(posterior);
    /// var level = member.Normal("level", member.Fitted("mean"), member.Fitted("sd"));
    /// member.Normal("y", level, 1, observed: y);
    /// var updated = member.Update();
    /// </code>
    /// </example>
    public Model(Posterior fitted)
    {
        ArgumentNullException.ThrowIfNull(fitted);
        _fitted = fitted;
    }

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
    /// <remarks>
    /// The weights it samples are recorded as "<paramref name="name"/> weights". The draws keep the interval of
    /// <paramref name="approximation"/> with them, so that <see cref="FittedGaussianProcess"/> can give the same curve
    /// to a later model.
    /// </remarks>
    /// <param name="name">A name for the curve.</param>
    /// <param name="approximation">The inputs the curve covers, and how finely it can vary.</param>
    /// <param name="lengthScale">The positive distance over which the curve changes appreciably.</param>
    /// <param name="amplitude">The non-negative prior standard deviation of the curve's height.</param>
    public GaussianProcess GaussianProcess(string name, Hsgp approximation, Expr lengthScale, Expr amplitude)
    {
        CheckCurve(name, lengthScale, amplitude);
        ArgumentNullException.ThrowIfNull(approximation);

        // Sampling standard normal weights and scaling them avoids a funnel between the weights and the amplitude.
        var weights = Parameter(
            WeightsName(name),
            new Normal(0, 1),
            new Dimension("wave", approximation.Waves),
            new WaveInterval(approximation.Centre, approximation.HalfWidth));

        return new GaussianProcess(approximation, approximation.WeightScales(lengthScale, amplitude) * weights);
    }

    /// <summary>
    /// The curve that the fitted model estimated with <see cref="GaussianProcess"/>, for use at any input that the
    /// fitted model's approximation covers.
    /// </summary>
    /// <remarks>
    /// The draws hold the approximation's interval with the curve's weights, so the curve here has the waves that the
    /// fit used. For a later update to use the curve too, record the weights as they are:
    /// <c>model.Deterministic("curve weights", model.Fitted("curve weights"))</c>.
    /// </remarks>
    /// <param name="name">The curve's name in the fitted model.</param>
    /// <param name="lengthScale">The length scale: its value from <see cref="Fitted"/>, unless the fit fixed it.</param>
    /// <param name="amplitude">The amplitude: its value from <see cref="Fitted"/>, unless the fit fixed it.</param>
    /// <exception cref="KeyNotFoundException">The fitted model recorded no weights for a curve of that name.</exception>
    /// <exception cref="ArgumentException">What the fitted model recorded by that name is not a curve's weights.</exception>
    public GaussianProcess FittedGaussianProcess(string name, Expr lengthScale, Expr amplitude)
    {
        CheckCurve(name, lengthScale, amplitude);

        var approximation = FittedVariable(WeightsName(name)).Approximation ?? throw new ArgumentException(
            $"The fitted model's '{WeightsName(name)}' are not the weights of a curve that GaussianProcess added.",
            nameof(name));

        return new GaussianProcess(
            approximation, approximation.WeightScales(lengthScale, amplitude) * Fitted(WeightsName(name)));
    }

    /// <summary>
    /// The value that the fitted model estimated for one of its parameters or deterministic quantities. It takes the
    /// value of each of the fit's draws in turn.
    /// </summary>
    /// <remarks>
    /// The result of <see cref="Update"/> holds only what this model records. To see how the new data changes a fitted
    /// value, record it: <c>model.Deterministic("spread", model.Fitted("spread"))</c>.
    /// </remarks>
    /// <param name="name">The name the fitted model gave it.</param>
    /// <exception cref="KeyNotFoundException">The fitted model recorded nothing by that name.</exception>
    public Expr Fitted(string name)
    {
        var variable = FittedVariable(name);

        if (_fittedInputs.Find(input => ReferenceEquals(input.Variable, variable)) is { } known)
        {
            return known.Value;
        }

        var value = new FittedExpr(_fittedLength, variable.Length);
        _fittedLength = checked(_fittedLength + variable.Length);
        _fittedInputs.Add(new FittedInput(variable, value));
        _inputs.Add(value);
        return value;
    }

    /// <summary>Adds a parameter to estimate, with <paramref name="prior"/> as its prior distribution.</summary>
    /// <returns>The parameter, for use in the rest of the model.</returns>
    public Expr Parameter(string name, Distribution prior, Dimension? dimension = null) =>
        Parameter(name, prior, dimension, interval: null);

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
        _hasData = true;
    }

    /// <summary>Records a calculated quantity with the draws, so that it has a posterior of its own.</summary>
    /// <returns><paramref name="value"/>.</returns>
    public Expr Deterministic(string name, Expr value)
    {
        ArgumentNullException.ThrowIfNull(value);
        AddName(name);

        // The weights of a fitted curve, recorded as they are, still weigh the same waves. Anything calculated from
        // them does not.
        var interval = _fittedInputs.Find(input => ReferenceEquals(input.Value, value))?.Variable.Interval;
        _tracked.Add(new TrackedVariable(name, value, interval));
        return value;
    }

    /// <summary>
    /// The log posterior density, up to a constant, over the unconstrained parameters. Create one for each thread.
    /// </summary>
    public ILogDensity Compile()
    {
        CheckNotFromAFit();
        CheckInputs();
        return new CompiledLogDensity(_logDensity, _parameterCount);
    }

    /// <summary>Draws from the posterior with the No-U-Turn Sampler.</summary>
    /// <param name="draws">The draws to keep from each chain.</param>
    /// <param name="tune">The warm-up draws in which each chain adapts. They are discarded.</param>
    /// <param name="chains">The number of independent chains, which run in parallel.</param>
    /// <param name="targetAccept">
    /// The average acceptance probability to aim for. If there are divergences, raise it towards 1: the sampler
    /// then takes smaller, slower steps.
    /// </param>
    /// <param name="maxTreeDepth">The most times a trajectory can double in length, from 1 to 31.</param>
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
        CheckNotFromAFit();

        if (_parameterCount == 0)
        {
            throw new InvalidOperationException("The model has no parameters to sample.");
        }

        CheckInputs();
        var settings = new SamplerSettings(draws, tune, chains, targetAccept, maxTreeDepth, seed ?? RandomSource.NewSeed());

        // Each chain needs a log density of its own. The model was checked above, so they need not check it again.
        var results = Sampler.Run(
            () => new CompiledLogDensity(_logDensity, _parameterCount), settings, cancellationToken);
        return Posterior.FromChains(_tracked, results, settings.Seed, cancellationToken);
    }

    /// <summary>
    /// Updates the fit this model was created from for the parameters and data added here, without sampling again.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For each fitted draw, draw any new parameters from their conditional priors and multiply the existing weight
    /// by the likelihood of the new data.
    /// </para>
    /// <para>
    /// If a few draws carry most of the weight, as <see cref="Posterior.ParetoK"/> shows, and the model has new
    /// parameters, the update resamples the draws and moves each one <paramref name="moves"/> times. The draws then
    /// count the same. <see cref="ResampleMove"/> describes how.
    /// </para>
    /// <para>
    /// Check the effective sample size for each estimate. Raising <paramref name="drawsEach"/> explores the new
    /// parameters more thoroughly. If the fitted draws poorly cover the values favoured by the new data, fit again
    /// with all the data.
    /// </para>
    /// </remarks>
    /// <param name="drawsEach">
    /// The values of the new parameters to draw for each draw of the fit. A model without new parameters uses each draw
    /// of the fit once.
    /// </param>
    /// <param name="seed">
    /// A seed that makes the result repeatable, or null to choose one at random. It can be the seed of the fit, or of an
    /// earlier update: each update takes random numbers that no step before it used.
    /// </param>
    /// <param name="moves">
    /// How many times to move each draw if the weights are too uneven. Zero keeps the weights however uneven they are.
    /// </param>
    /// <param name="cancellationToken">Stops the update early.</param>
    /// <returns>
    /// The new parameters and deterministic quantities, with a weight for each draw unless the draws were moved.
    /// </returns>
    public Posterior Update(
        int drawsEach = 10, ulong? seed = null, int moves = 10, CancellationToken cancellationToken = default)
    {
        var fitted = _fitted ?? throw new InvalidOperationException(
            "This model was not created from a fit, so there is nothing to update. Call Sample to fit it.");

        ArgumentOutOfRangeException.ThrowIfLessThan(drawsEach, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(moves);

        if (_tracked.Count == 0)
        {
            throw new InvalidOperationException(
                "The model records nothing. Add a parameter, or record a fitted value with Deterministic.");
        }

        CheckInputs();

        return Reweighting.Run(
            fitted,
            new UpdateDefinition(_fittedInputs, _newParameters, _logPrior, _logDensity, _hasData, _tracked),
            drawsEach,
            moves,
            seed ?? RandomSource.NewSeed(),
            cancellationToken);
    }

    /// <summary>The name under which the draws hold the weights of a curve's waves.</summary>
    private static string WeightsName(string curve) => $"{curve} weights";

    private static void CheckCurve(string name, Expr lengthScale, Expr amplitude)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(lengthScale);
        ArgumentNullException.ThrowIfNull(amplitude);
        ArgumentOutOfRangeException.ThrowIfNotEqual(lengthScale.Length, 1);
        ArgumentOutOfRangeException.ThrowIfNotEqual(amplitude.Length, 1);
        if (lengthScale is Constant length && length.Values[0] is not (> 0 and <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(lengthScale), "The length scale must be positive and finite.");
        }

        if (amplitude is Constant height && height.Values[0] is not (>= 0 and <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(amplitude), "The amplitude must be non-negative and finite.");
        }
    }

    /// <summary>
    /// Adds a parameter. <paramref name="interval"/> says where a curve's waves lie, if the parameter is their weights.
    /// </summary>
    private Expr Parameter(string name, Distribution prior, Dimension? dimension, WaveInterval? interval)
    {
        ArgumentNullException.ThrowIfNull(prior);
        var length = dimension?.Length ?? prior.Length;
        ArgumentOutOfRangeException.ThrowIfLessThan(length, 1, nameof(dimension));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(length, Array.MaxLength - _parameterCount, nameof(dimension));

        if (prior.Length != 1 && prior.Length != length)
        {
            throw new ArgumentException(
                $"The prior has length {prior.Length}, but the dimension has length {length}.", nameof(prior));
        }

        // An update draws a new parameter from its prior, so it needs a distribution that can be drawn from.
        if (_fitted is not null)
        {
            _ = prior.Parameters;
        }

        // NUTS works on an unbounded scale. A fit needs it to sample every parameter, and an update needs it to move
        // new parameters when their weights are too uneven: see ResampleMove.
        var parameter = new ParameterExpr(_parameterCount, length);
        var (value, logJacobian) = Transform.Constrain(parameter, prior.Support);
        var logDensity = Sum(prior.LogDensity(value));

        if (logJacobian is not null)
        {
            logDensity += Sum(logJacobian);
        }

        AddName(name);

        if (_fitted is null)
        {
            _logDensity += logDensity;
        }
        else
        {
            // The prior's density does not weigh the draws, but it is part of the target if they are moved.
            _logPrior += logDensity;
            _newParameters.Add(new NewParameter(name, parameter, prior));
        }

        _parameterCount += length;
        _inputs.Add(parameter);
        _tracked.Add(new TrackedVariable(name, value, interval));
        return value;
    }

    private PosteriorVariable FittedVariable(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);

        var fitted = _fitted ?? throw new InvalidOperationException(
            "This model was not created from a fit, so it has no fitted values. Pass the fit's draws to the constructor.");

        return fitted[name];
    }

    private void CheckNotFromAFit()
    {
        if (_fitted is not null)
        {
            throw new InvalidOperationException(
                "This model adds to a fit, so NUTS cannot sample it. Call Update to weigh the fit's draws.");
        }
    }

    /// <summary>
    /// Throws if the model uses a parameter or a fitted value that another model made. An evaluator finds each of them
    /// by its place among this model's own, so one from elsewhere would take the value of something else, with no error.
    /// </summary>
    private void CheckInputs()
    {
        var pending = new Stack<Expr>([_logDensity, _logPrior, .. _tracked.Select(static variable => variable.Value)]);

        foreach (var parameter in _newParameters)
        {
            foreach (var input in parameter.Prior.Parameters)
            {
                pending.Push(input);
            }
        }

        var seen = new HashSet<Expr>(ReferenceEqualityComparer.Instance);

        while (pending.TryPop(out var expression))
        {
            if (!seen.Add(expression))
            {
                continue;
            }

            if (expression is ParameterExpr or FittedExpr && !_inputs.Contains(expression))
            {
                throw new InvalidOperationException(
                    "The model uses a parameter or a fitted value of another model. A model can use only its own. "
                    + "For a value that a fit estimated, create the model from the fit's draws and call Fitted with "
                    + "the value's name.");
            }

            foreach (var input in expression.Inputs)
            {
                pending.Push(input);
            }
        }
    }

    private void AddName(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);

        if (name.Any(char.IsControl))
        {
            throw new ArgumentException("A variable name cannot contain control characters.", nameof(name));
        }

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
/// <param name="Name">The name given in the model.</param>
/// <param name="Value">What to calculate for each draw.</param>
/// <param name="Interval">Where a curve's waves lie, if the value is the weights of those waves. Otherwise null.</param>
internal sealed record TrackedVariable(string Name, Expr Value, WaveInterval? Interval = null);
