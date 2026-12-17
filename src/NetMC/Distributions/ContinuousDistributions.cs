using static NetMC.Functions;

namespace NetMC;

/// <summary>The normal distribution.</summary>
public sealed class Normal(Expr mean, Expr sd) : Distribution
{
    private static readonly double s_logConstant = -0.5 * Math.Log(2 * Math.PI);

    /// <inheritdoc/>
    public override int Length => BroadcastLength(mean, sd);

    /// <inheritdoc/>
    public override Support Support => Support.Real;

    /// <inheritdoc/>
    public override Expr LogDensity(Expr value) => s_logConstant - Log(sd) - (0.5 * Square((value - mean) / sd));
}

/// <summary>The positive half of a normal distribution centred on zero, often used as a prior for a scale.</summary>
public sealed class HalfNormal(Expr scale) : Distribution
{
    private static readonly double s_logConstant = 0.5 * Math.Log(2 / Math.PI);

    /// <inheritdoc/>
    public override int Length => scale.Length;

    /// <inheritdoc/>
    public override Support Support => Support.Positive;

    /// <inheritdoc/>
    public override Expr LogDensity(Expr value) => s_logConstant - Log(scale) - (0.5 * Square(value / scale));
}

/// <summary>
/// The distribution of a positive number whose logarithm is normal. Its median is e raised to
/// <paramref name="meanOfLog"/>.
/// </summary>
public sealed class LogNormal(Expr meanOfLog, Expr sdOfLog) : Distribution
{
    private readonly Normal _log = new(meanOfLog, sdOfLog);

    /// <inheritdoc/>
    public override int Length => _log.Length;

    /// <inheritdoc/>
    public override Support Support => Support.Positive;

    /// <inheritdoc/>
    public override Expr LogDensity(Expr value)
    {
        var log = Log(value);
        return _log.LogDensity(log) - log;
    }

    internal override void CheckObserved(Constant observed)
    {
        base.CheckObserved(observed);

        if (observed.Values.Contains(0))
        {
            throw new ArgumentException("LogNormal does not allow the value 0.", nameof(observed));
        }
    }
}

/// <summary>The beta distribution, with mean alpha / (alpha + beta).</summary>
public sealed class Beta(Expr alpha, Expr beta) : Distribution
{
    /// <inheritdoc/>
    public override int Length => BroadcastLength(alpha, beta);

    /// <inheritdoc/>
    public override Support Support => Support.UnitInterval;

    /// <inheritdoc/>
    public override Expr LogDensity(Expr value) =>
        ((alpha - 1) * Log(value)) + ((beta - 1) * LogOneMinus(value))
        + LogGamma(alpha + beta) - LogGamma(alpha) - LogGamma(beta);
}
