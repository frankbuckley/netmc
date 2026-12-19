using System.Numerics.Tensors;

namespace NetMC;

/// <summary>
/// Pareto smoothed importance sampling (PSIS). It steadies estimates from weighted draws, and says whether to trust
/// them.
/// </summary>
/// <remarks>
/// <para>
/// See Vehtari, Simpson, Gelman, Yao and Gabry (2024), "Pareto smoothed importance sampling", Journal of Machine
/// Learning Research 25(72), https://jmlr.org/papers/v25/19-556.html. The steps follow ArviZ. ArviZ gives no
/// estimate for a tail it cannot fit. Here, as in R's loo package, which the paper's authors maintain, Pareto k is
/// then +∞, so that the diagnostic errs on the side of caution. The exception is a tail of equal weights, where
/// there is nothing to fit but no draw stands out.
/// </para>
/// <para>
/// An estimate from weighted draws is unreliable when a few draws can carry most of the weight. Those draws then
/// decide the estimate, and they change greatly from one set of draws to the next. Extreme value theory says that the
/// largest values of almost any distribution follow a generalised Pareto distribution. Its shape, k, says how heavy
/// the tail is. The weights have a finite variance only if k &lt; 1/2, and a finite mean only if k &lt; 1.
/// </para>
/// <para>
/// PSIS fits that distribution to the largest weights, and gives each of them the quantile of the fit that its rank
/// expects. That removes most of the noise in the largest weights, at the cost of a small bias. The estimate of k is
/// the diagnostic. Below <see cref="Threshold"/>, estimates from the smoothed weights are reliable.
/// </para>
/// </remarks>
public static class ParetoSmoothing
{
    /// <summary>A fit to fewer of the largest weights than this would say nothing useful.</summary>
    private const int MinimumTail = 5;

    /// <summary>The gap between 1 and the next double, 2^-52. NumPy calls it finfo(float).eps.</summary>
    private const double MachineEpsilon = 2.220446049250313e-16;

    /// <summary>
    /// The highest Pareto k for which estimates from this many smoothed weights are reliable: 1 - 1 / log10(S) for S
    /// draws, and never more than 0.7.
    /// </summary>
    /// <remarks>
    /// The heavier the tail, the more slowly the error of an estimate falls as draws are added. Vehtari et al. (2024)
    /// find that about 10^(1 / (1 - k)) draws are needed, and this is that rule turned round. Above 0.7 the number of
    /// draws needed is impractical, and the bias of smoothing grows.
    /// </remarks>
    /// <param name="draws">The number of draws, across all chains.</param>
    public static double Threshold(long draws)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(draws, 1);
        return Math.Min(1 - (1 / Math.Log10(draws)), 0.7);
    }

    /// <summary>Smooths the largest of a set of importance weights, and estimates the shape of their tail.</summary>
    /// <param name="logRatios">
    /// The log of each draw's weight, known only up to a constant. A value of -∞ gives a draw no weight.
    /// </param>
    /// <param name="relativeEfficiency">
    /// The effective sample size of the weights divided by their number: 1 for independent draws. Correlated draws
    /// carry less information, so a longer tail is fitted.
    /// </param>
    /// <returns>
    /// The log of each smoothed weight, in the same order, and Pareto k, the estimated shape of the tail. The
    /// exponentials of the log weights add up to 1. Pareto k is +∞ if the tail cannot be fitted, as when there are
    /// fewer than 25 draws or too few draws carry any weight to fill the tail. It is -∞ if the largest weights are all
    /// equal, so that no draw stands out.
    /// </returns>
    public static SmoothedWeights Smooth(ReadOnlySpan<double> logRatios, double relativeEfficiency = 1)
    {
        if (logRatios.IsEmpty)
        {
            throw new ArgumentException("There must be at least one weight.", nameof(logRatios));
        }

        if (!(relativeEfficiency > 0) || double.IsPositiveInfinity(relativeEfficiency))
        {
            throw new ArgumentOutOfRangeException(
                nameof(relativeEfficiency), relativeEfficiency, "The relative efficiency must be above zero and finite.");
        }

        // NaN lies in no range, so this finds it too.
        if (logRatios.ContainsAnyExceptInRange(double.NegativeInfinity, double.MaxValue))
        {
            throw new ArgumentException("No weight can be infinite or NaN.", nameof(logRatios));
        }

        // Shift the logs so that the largest weight is 1, and no exponential can overflow.
        var highest = TensorPrimitives.Max(logRatios);

        if (double.IsNegativeInfinity(highest))
        {
            throw new ArgumentException("At least one draw must have a weight above zero.", nameof(logRatios));
        }

        var logWeights = new double[logRatios.Length];
        TensorPrimitives.Subtract(logRatios, highest, logWeights);

        var paretoK = SmoothTail(logWeights, TailLength(logWeights.Length, relativeEfficiency));
        TensorPrimitives.Subtract(logWeights, LogSumExp(logWeights), logWeights);
        return new SmoothedWeights(logWeights, paretoK);
    }

    /// <summary>
    /// Smooths the weights of the draws of several chains together. The draws of each chain are correlated, which
    /// the effective sample size of the weights allows for.
    /// </summary>
    internal static (double[][] LogWeights, double ParetoK) SmoothChains(double[][] logWeights)
    {
        var draws = logWeights[0].Length;
        var (smoothed, paretoK) = Smooth([.. logWeights.SelectMany(static chain => chain)], RelativeEfficiency(logWeights));

        return ([.. Enumerable.Range(0, logWeights.Length).Select(chain => smoothed[(chain * draws)..((chain + 1) * draws)])],
            paretoK);
    }

    /// <summary>
    /// How many of the largest weights to fit, out of S. It is 3 √(S / r) for a relative efficiency r, or S / 5 when
    /// S r is no more than 225. Either way it is no more than S / 5.
    /// </summary>
    internal static int TailLength(int draws, double relativeEfficiency) =>
        draws * relativeEfficiency > 225 ? (int)Math.Floor(3 * Math.Sqrt(draws / relativeEfficiency)) : draws / 5;

    /// <summary>
    /// Estimates the shape and scale of a generalised Pareto distribution from how far values exceed its threshold.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The distribution has density (1 / σ) (1 + k x / σ)^(-1 / k - 1) for x &gt; 0. Zhang and Stephens (2009),
    /// https://doi.org/10.1198/tech.2009.08017, write it in terms of θ = -k / σ. For a given θ, the shape that fits
    /// best is then the mean of log(1 - θ x). They average θ over a grid, weighting each point by how well it fits.
    /// That is quick and more stable than maximising the likelihood.
    /// </para>
    /// <para>
    /// A short tail can give a wild estimate. Vehtari et al. (2024) therefore add a weakly informative prior on the
    /// shape, worth 10 values, centred on 0.5.
    /// </para>
    /// </remarks>
    /// <param name="sorted">The amounts above the threshold, lowest first.</param>
    /// <returns>The estimates, or +∞ and NaN if the values do not look like a tail.</returns>
    internal static (double Shape, double Scale) FitGeneralisedPareto(ReadOnlySpan<double> sorted)
    {
        const double PriorScale = 3;
        const double PriorValues = 10;
        const double PriorShape = 0.5;

        var count = sorted.Length;
        var quartile = sorted[(int)((count / 4.0) + 0.5) - 1];

        if (!(quartile > 0))
        {
            // The grid divides by the first quartile. At least a quarter of the values are zero, so they do not look
            // like a tail. When the values are weights, this happens if many equal the largest weight below the tail.
            return (double.PositiveInfinity, double.NaN);
        }

        // The grid is denser where the likelihood is usually highest.
        var gridSize = 30 + (int)Math.Sqrt(count);
        var thetas = new double[gridSize];
        var logLikelihoods = new double[gridSize];

        for (var j = 0; j < gridSize; j++)
        {
            var theta = (1 / sorted[^1]) + ((1 - Math.Sqrt(gridSize / (j + 0.5))) / (PriorScale * quartile));
            var shape = MeanLogOneMinus(theta, sorted);
            thetas[j] = theta;
            logLikelihoods[j] = count * (Math.Log(-theta / shape) - shape - 1);
        }

        // The posterior mean of θ. Points of negligible weight are left out, as ArviZ and loo leave them out.
        var total = LogSumExp(logLikelihoods);
        var weightSum = 0.0;
        var weightedTheta = 0.0;

        for (var j = 0; j < gridSize; j++)
        {
            var weight = Math.Exp(logLikelihoods[j] - total);

            if (weight >= 10 * MachineEpsilon)
            {
                weightSum += weight;
                weightedTheta += weight * thetas[j];
            }
        }

        var bestTheta = weightedTheta / weightSum;
        var bestShape = MeanLogOneMinus(bestTheta, sorted);
        var scale = -bestShape / bestTheta;
        bestShape = ((count * bestShape) + (PriorValues * PriorShape)) / (count + PriorValues);

        return double.IsNaN(bestShape) ? (double.PositiveInfinity, double.NaN) : (bestShape, scale);
    }

    /// <summary>
    /// Replaces the largest weights with quantiles of a generalised Pareto distribution fitted to them, and returns
    /// its shape.
    /// </summary>
    /// <param name="logWeights">The log weights, the largest of which is 0.</param>
    /// <param name="tailLength">How many of the largest weights to fit.</param>
    private static double SmoothTail(double[] logWeights, int tailLength)
    {
        if (tailLength < MinimumTail)
        {
            return double.PositiveInfinity;
        }

        // Sort a copy, keeping track of where each weight came from.
        var draws = logWeights.Length;
        var sorted = (double[])logWeights.Clone();
        var order = new int[draws];

        for (var i = 0; i < draws; i++)
        {
            order[i] = i;
        }

        Array.Sort(sorted, order);

        var start = draws - tailLength;
        var tail = sorted.AsSpan(start);
        var largest = tail[^1];

        if (Math.Exp(tail[0]) == 0)
        {
            // Too few draws carry any weight to fill the tail. Smoothing would also give a draw without weight the
            // weight of its rank, as though the new data allowed it.
            return double.PositiveInfinity;
        }

        if (tail[0] == largest)
        {
            // The largest weights are all equal, so none stands out and there is nothing to smooth. Bounded weights
            // have a negative shape, and a tail with no spread at all is the limit as the shape falls without end.
            return double.NegativeInfinity;
        }

        // The fit describes how far each weight in the tail exceeds the largest weight below the tail.
        var threshold = Math.Exp(sorted[start - 1]);
        var exceedances = new double[tailLength];

        for (var i = 0; i < tailLength; i++)
        {
            exceedances[i] = Math.Exp(tail[i]) - threshold;
        }

        var (shape, scale) = FitGeneralisedPareto(exceedances);

        if (!double.IsFinite(shape) || !(scale > 0) || double.IsPositiveInfinity(scale))
        {
            return double.PositiveInfinity;
        }

        for (var i = 0; i < tailLength; i++)
        {
            // The i-th lowest of n values from a distribution lies near its quantile at (i + 1/2) / n. A smoothed
            // weight cannot exceed the largest weight before smoothing.
            var quantile = Quantile((i + 0.5) / tailLength, shape, scale);
            logWeights[order[start + i]] = Math.Min(Math.Log(threshold + quantile), largest);
        }

        return shape;
    }

    /// <summary>The quantile of a generalised Pareto distribution whose threshold is 0.</summary>
    private static double Quantile(double probability, double shape, double scale)
    {
        var logAbove = SpecialFunctions.LogOnePlus(-probability);

        // As the shape tends to 0 the distribution becomes exponential.
        return shape == 0 ? -scale * logAbove : scale * SpecialFunctions.ExpMinusOne(-shape * logAbove) / shape;
    }

    /// <summary>
    /// The effective sample size of the weights, divided by their number. It is 1 if the effective sample size cannot
    /// be estimated, as when every weight is the same.
    /// </summary>
    private static double RelativeEfficiency(double[][] logWeights)
    {
        var highest = logWeights.Max(static chain => TensorPrimitives.Max<double>(chain));
        var weights = logWeights.Select(chain =>
        {
            var result = new double[chain.Length];
            TensorPrimitives.Subtract(chain, highest, result);
            TensorPrimitives.Exp(result, result);
            return result;
        }).ToArray();

        var relative = ChainDiagnostics.EffectiveSampleSize(weights) / ((double)weights.Length * weights[0].Length);
        return relative > 0 && double.IsFinite(relative) ? relative : 1;
    }

    private static double MeanLogOneMinus(double theta, ReadOnlySpan<double> values)
    {
        var sum = 0.0;

        foreach (var value in values)
        {
            sum += SpecialFunctions.LogOnePlus(-theta * value);
        }

        return sum / values.Length;
    }

    private static double LogSumExp(ReadOnlySpan<double> values)
    {
        var highest = TensorPrimitives.Max(values);

        if (!double.IsFinite(highest))
        {
            return highest;
        }

        var sum = 0.0;

        foreach (var value in values)
        {
            sum += Math.Exp(value - highest);
        }

        return highest + Math.Log(sum);
    }
}

/// <summary>Importance weights after Pareto smoothing.</summary>
/// <param name="LogWeights">The log of each draw's smoothed weight, in the order given. The weights add up to 1.</param>
/// <param name="ParetoK">The estimated shape of the tail of the weights. See <see cref="ParetoSmoothing"/>.</param>
public sealed record SmoothedWeights(double[] LogWeights, double ParetoK);
