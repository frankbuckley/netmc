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
