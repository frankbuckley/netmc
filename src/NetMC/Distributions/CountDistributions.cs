using static NetMC.Functions;

namespace NetMC;

/// <summary>The number of successes in a fixed number of independent trials.</summary>
public sealed class Binomial(Constant trials, Expr probability) : Distribution
{
    /// <inheritdoc/>
    public override int Length => BroadcastLength(trials, probability);

    /// <inheritdoc/>
    public override Support Support => Support.Count;

    /// <inheritdoc/>
    public override Expr LogDensity(Expr value) =>
        LogGamma(trials + 1) - LogGamma(value + 1) - LogGamma(trials - value + 1)
        + (value * Log(probability)) + ((trials - value) * LogOneMinus(probability));

    internal override void CheckObserved(Constant observed)
    {
        base.CheckObserved(observed);

        var failures = (Constant)(trials - observed);

        for (var i = 0; i < failures.Length; i++)
        {
            if (failures.Values[i] < 0)
            {
                throw new ArgumentException($"Observation {i} has more successes than trials.", nameof(observed));
            }
        }
    }
}
