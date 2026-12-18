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
        + LogPower(probability, value) + LogPower(probability, trials - value, complement: true);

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
    public static Expr LogWays(Constant trials, Expr successes)
    {
        // For k rare successes (or failures), use the k factors ending at trials. Subtracting the logs
        // of two large factorials can lose even the entire answer when k is small.
        if (successes is Constant counts
            && trials.Values.ContainsAnyExceptInRange(0, SpecialFunctions.RearrangeFrom - 1))
        {
            var smaller = new double[BroadcastLength(trials, counts)];

            for (var i = 0; i < smaller.Length; i++)
            {
                var n = Element(trials.Values, i);
                var k = Element(counts.Values, i);
                smaller[i] = Math.Min(k, n - k);
            }

            Expr count = smaller;
            return LogRisingPower(trials - count + 1, count) - LogGamma(count + 1);
        }

        return LogGamma(trials + 1) - LogGamma(successes + 1) - LogGamma(trials - successes + 1);
    }

    /// <summary>Throws unless every trial count is a whole number at least as large as the successes.</summary>
    public static void Check(Constant trials, Constant observed)
    {
        var length = BroadcastLength(trials, observed);

        for (var i = 0; i < length; i++)
        {
            var total = Element(trials.Values, i);

            if (total < Element(observed.Values, i))
            {
                throw new ArgumentException($"Observation {i} has more successes than trials.", nameof(observed));
            }

            if (!double.IsInteger(total))
            {
                throw new ArgumentException($"Observation {i} does not have a whole number of trials.", nameof(trials));
            }
        }
    }
}
