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

    internal override Expr[] Parameters => [mean, sd];

    internal override void Draw(RandomSource random, GraphEvaluator parameters, Span<double> values)
    {
        var means = parameters.Value(0);
        var sds = parameters.Value(1);

        for (var i = 0; i < values.Length; i++)
        {
            var centre = Element(means, i);
            var spread = Element(sds, i);
            values[i] = double.IsFinite(centre) && spread is > 0 and <= double.MaxValue
                ? centre + (spread * random.NextNormal())
                : double.NaN;
        }
    }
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

    internal override Expr[] Parameters => [scale];

    internal override void Draw(RandomSource random, GraphEvaluator parameters, Span<double> values)
    {
        var scales = parameters.Value(0);

        for (var i = 0; i < values.Length; i++)
        {
            var spread = Element(scales, i);
            values[i] = spread is > 0 and <= double.MaxValue ? spread * Math.Abs(random.NextNormal()) : double.NaN;
        }
    }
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

    internal override Expr[] Parameters => _log.Parameters;

    internal override void Draw(RandomSource random, GraphEvaluator parameters, Span<double> values)
    {
        _log.Draw(random, parameters, values);

        for (var i = 0; i < values.Length; i++)
        {
            var value = Math.Exp(values[i]);
            // A log-normal draw must be positive, even when exponentiation underflows.
            values[i] = value == 0 ? double.NaN : value;
        }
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

    internal override Expr[] Parameters => [alpha, beta];

    /// <summary>
    /// Draws two gamma numbers, x with shape alpha and y with shape beta. Then x / (x + y) follows the beta distribution.
    /// </summary>
    internal override void Draw(RandomSource random, GraphEvaluator parameters, Span<double> values)
    {
        var alphas = parameters.Value(0);
        var betas = parameters.Value(1);

        for (var i = 0; i < values.Length; i++)
        {
            var logX = random.NextLogGamma(Element(alphas, i));
            var logY = random.NextLogGamma(Element(betas, i));

            // The same ratio, from the logarithms: x and y can be too small to hold as numbers.
            values[i] = 1 / (1 + Math.Exp(logY - logX));
        }
    }
}
