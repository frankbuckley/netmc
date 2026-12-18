namespace NetMC;

internal sealed record SamplerSettings
{
    public SamplerSettings(int draws, int tune, int chains, double targetAccept, int maxTreeDepth, ulong seed)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(draws, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(tune);
        ArgumentOutOfRangeException.ThrowIfLessThan(chains, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxTreeDepth, 1);
        // A full trajectory takes 2^maxTreeDepth - 1 leapfrog steps, recorded as an int.
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxTreeDepth, 31);

        if (targetAccept is not (> 0 and < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(targetAccept), targetAccept, "Must be between 0 and 1.");
        }

        (Draws, Tune, Chains, TargetAccept, MaxTreeDepth, Seed) =
            (draws, tune, chains, targetAccept, maxTreeDepth, seed);
    }

    public int Draws { get; }

    public int Tune { get; }

    public int Chains { get; }

    public double TargetAccept { get; }

    public int MaxTreeDepth { get; }

    public ulong Seed { get; }
}

/// <summary>What the sampler did to make one draw.</summary>
/// <param name="LogDensity">The log density at the draw, up to a constant.</param>
/// <param name="AcceptanceProbability">The average acceptance probability along the trajectory.</param>
/// <param name="StepSize">The time step of the simulation.</param>
/// <param name="TreeDepth">How many times the trajectory doubled.</param>
/// <param name="LeapfrogSteps">The gradients evaluated.</param>
/// <param name="Diverged">
/// Whether the simulation broke down. Even a few divergences suggest the sampler is missing part of the posterior.
/// </param>
public readonly record struct DrawStatistics(
    double LogDensity,
    double AcceptanceProbability,
    double StepSize,
    int TreeDepth,
    int LeapfrogSteps,
    bool Diverged);

/// <summary>One chain's kept draws, on the unconstrained scale.</summary>
internal sealed record ChainResult(double[][] Positions, DrawStatistics[] Statistics);

/// <summary>Runs independent chains, each of which adapts during warm-up and then samples.</summary>
internal static class Sampler
{
    private const int StartAttempts = 100;

    public static ChainResult[] Run(
        Func<ILogDensity> createTarget, SamplerSettings settings, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var tasks = new Task<ChainResult>[settings.Chains];

        for (var i = 0; i < tasks.Length; i++)
        {
            var random = new RandomSource(settings.Seed, stream: (ulong)i);
            tasks[i] = Task.Run(
                () => RunChain(createTarget(), random, settings, cancellationToken), cancellationToken);
        }

        return Task.WhenAll(tasks).GetAwaiter().GetResult();
    }

    private static ChainResult RunChain(
        ILogDensity target, RandomSource random, SamplerSettings settings, CancellationToken cancellationToken)
    {
        var nuts = new Nuts(target, random, settings.MaxTreeDepth, cancellationToken);
        var point = FindStart(nuts, target.Dimension, random);
        point = WarmUp(nuts, point, target.Dimension, settings, cancellationToken);

        var positions = new double[settings.Draws][];
        var statistics = new DrawStatistics[settings.Draws];

        for (var i = 0; i < settings.Draws; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            (point, statistics[i]) = nuts.Next(point);
            positions[i] = point.Position;
        }

        return new ChainResult(positions, statistics);
    }

    /// <summary>Starts each chain somewhere different, so that agreement between chains means something.</summary>
    private static PhasePoint FindStart(Nuts nuts, int dimension, RandomSource random)
    {
        for (var attempt = 0; attempt < StartAttempts; attempt++)
        {
            var position = new double[dimension];

            for (var i = 0; i < dimension; i++)
            {
                position[i] = (4 * random.NextDouble()) - 2;
            }

            var point = nuts.PointAt(position);

            if (double.IsFinite(point.LogDensity) && point.Gradient.All(double.IsFinite))
            {
                return point;
            }
        }

        throw new InvalidOperationException(
            $"None of {StartAttempts} random starting points had a finite log density and gradient. "
            + "Check the model for priors or data that rule out every value.");
    }

    private static PhasePoint WarmUp(
        Nuts nuts, PhasePoint point, int dimension, SamplerSettings settings, CancellationToken cancellationToken)
    {
        nuts.StepSize = nuts.FindReasonableStepSize(point);

        if (settings.Tune == 0)
        {
            return point;
        }

        var schedule = new WarmupSchedule(settings.Tune);
        var stepSize = new StepSizeAdaptation(settings.TargetAccept);
        var variances = new VarianceEstimator(dimension);
        stepSize.Restart(nuts.StepSize);

        for (var draw = 0; draw < settings.Tune; draw++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            (point, var statistics) = nuts.Next(point);
            nuts.StepSize = stepSize.Update(statistics.AcceptanceProbability);

            if (schedule.IsInWindow(draw))
            {
                variances.Add(point.Position);
            }

            if (schedule.EndsWindow(draw))
            {
                // The new mass matrix changes the scale, so the old step size no longer applies.
                nuts.InverseMass = variances.Estimate();
                variances = new VarianceEstimator(dimension);
                nuts.StepSize = nuts.FindReasonableStepSize(point);
                stepSize.Restart(nuts.StepSize);
            }
        }

        nuts.StepSize = stepSize.Averaged;
        return point;
    }
}
