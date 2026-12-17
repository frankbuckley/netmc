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
        Trials.LogWays(trials, value)
        + LogPower(probability, value) + LogPower(OneMinus(probability), trials - value);

    internal override void CheckObserved(Constant observed)
    {
        base.CheckObserved(observed);
        Trials.Check(trials, observed);
    }
}

/// <summary>
/// The number of successes in a fixed number of trials, when the probability of success itself varies between
/// observations and follows a beta distribution.
/// </summary>
/// <param name="trials">The number of trials behind each count.</param>
/// <param name="mean">The average probability of success.</param>
/// <param name="concentration">
/// How closely the probabilities gather around the mean: the sum of the beta distribution's parameters. As it grows, the
/// counts become binomial.
/// </param>
public sealed class BetaBinomial(Constant trials, Expr mean, Expr concentration) : Distribution
{
    /// <inheritdoc/>
    public override int Length => BroadcastLength(trials, mean, concentration);

    /// <inheritdoc/>
    public override Support Support => Support.Count;

    /// <inheritdoc/>
    public override Expr LogDensity(Expr value)
    {
        var alpha = mean * concentration;
        var beta = OneMinus(mean) * concentration;

        return Trials.LogWays(trials, value)
            + LogRisingPower(alpha, value) + LogRisingPower(beta, trials - value)
            - LogRisingPower(concentration, trials);
    }

    internal override void CheckObserved(Constant observed)
    {
        base.CheckObserved(observed);
        Trials.Check(trials, observed);
    }
}

internal static class Trials
{
    /// <summary>The log of the number of orders in which the successes could have come: "trials choose successes".</summary>
    public static Expr LogWays(Expr trials, Expr successes) =>
        LogGamma(trials + 1) - LogGamma(successes + 1) - LogGamma(trials - successes + 1);

    /// <summary>Throws unless every count of failures is a whole number from zero.</summary>
    public static void Check(Constant trials, Constant observed)
    {
        var failures = (Constant)(trials - observed);

        for (var i = 0; i < failures.Length; i++)
        {
            if (failures.Values[i] < 0)
            {
                throw new ArgumentException($"Observation {i} has more successes than trials.", nameof(observed));
            }

            if (!double.IsInteger(failures.Values[i]))
            {
                throw new ArgumentException($"Observation {i} does not have a whole number of trials.", nameof(trials));
            }
        }
    }
}
