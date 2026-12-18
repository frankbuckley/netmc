using System.Numerics.Tensors;

namespace NetMC;

/// <summary>Checks on whether chains have converged, and how much information their draws carry.</summary>
/// <remarks>
/// Both follow Vehtari et al. (2021), https://doi.org/10.1214/20-BA1221, without the rank normalisation that the
/// paper adds for heavy-tailed quantities.
/// </remarks>
public static class ChainDiagnostics
{
    private const int MinimumDraws = 4;

    /// <summary>
    /// Compares the variation between chains with the variation within them. Values above about 1.01 suggest the
    /// chains have not settled on the same distribution.
    /// </summary>
    /// <param name="chains">The draws of one quantity from each chain, all the same length.</param>
    public static double SplitRHat(IReadOnlyList<double[]> chains)
    {
        var halves = Split(chains);

        if (halves is null)
        {
            return double.NaN;
        }

        var (within, total) = Variances(halves);
        return Math.Sqrt(total / within);
    }

    /// <summary>
    /// The number of independent draws that would estimate the mean as precisely as these do. Successive draws are
    /// correlated, so it is usually lower than the number of draws.
    /// </summary>
    /// <param name="chains">The draws of one quantity from each chain, all the same length.</param>
    public static double EffectiveSampleSize(IReadOnlyList<double[]> chains)
    {
        var halves = Split(chains);

        if (halves is null)
        {
            return double.NaN;
        }

        var draws = halves[0].Length;
        var (within, total) = Variances(halves);

        if (!(total > 0))
        {
            return double.NaN;
        }

        var centred = halves.ConvertAll(static half =>
        {
            var result = new double[half.Length];
            TensorPrimitives.Subtract(half, TensorPrimitives.Average<double>(half), result);
            return result;
        });

        // Geyer's rule: sums of neighbouring pairs of autocorrelations are positive and decreasing. Stop at the first
        // pair that is not positive, because from there on the estimates are noise.
        var sumOfPairs = 0.0;
        var previousPair = double.PositiveInfinity;
        var remainder = 0.0;

        for (var lag = 0; lag + 1 < draws; lag += 2)
        {
            var even = lag == 0 ? 1 : Autocorrelation(lag);
            var pair = even + Autocorrelation(lag + 1);

            if (!(pair > 0))
            {
                // Stan and ArviZ count the first half of that pair once if it is positive, for negatively
                // correlated draws.
                remainder = Math.Max(0, even);
                break;
            }

            previousPair = Math.Min(previousPair, pair);
            sumOfPairs += previousPair;
        }

        double count = halves.Count * draws;
        var correlationTime = Math.Max((2 * sumOfPairs) - 1 + remainder, 1 / Math.Log10(count));
        return count / correlationTime;

        double Autocorrelation(int lag)
        {
            var covariance = centred.Average(x => TensorPrimitives.Dot<double>(x.AsSpan(lag), x.AsSpan(0, draws - lag)) / draws);
            return 1 - ((within - covariance) / total);
        }
    }

    /// <summary>
    /// The effective sample size of weighted draws: the number of independent draws of equal weight that would estimate
    /// the mean as precisely.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A weighted mean is one average divided by another. Its error is close to the average of weight × (draw - mean),
    /// divided by the average weight: see Owen (2013), "Monte Carlo theory, methods and examples", section 9.2,
    /// https://artowen.su.domains/mc/. The effective sample size of those products therefore allows both for uneven
    /// weights and for correlation between successive draws. With equal weights, the result is the same as without them.
    /// </para>
    /// <para>
    /// That estimate measures each draw from the weighted mean, so it fails when one draw has most of the weight: the
    /// draw sets the mean itself, and seems to have no error. Section 9.3 of the book warns of this. The heaviest draw
    /// alone gives the mean a variance of its share of the weight, squared, times the variance of the draws. The result
    /// is therefore never more than 1 / share², before the allowance for correlation, and it is 1 when one draw has all
    /// the weight.
    /// </para>
    /// </remarks>
    /// <param name="chains">The draws of one quantity from each chain, all the same length.</param>
    /// <param name="weights">The weight of each draw, zero or more. They need not add up to 1.</param>
    public static double EffectiveSampleSize(IReadOnlyList<double[]> chains, IReadOnlyList<double[]> weights)
    {
        ArgumentNullException.ThrowIfNull(chains);
        ArgumentNullException.ThrowIfNull(weights);

        if (weights.Count != chains.Count || chains.Where((chain, i) => chain.Length != weights[i].Length).Any())
        {
            throw new ArgumentException("Every draw must have a weight.", nameof(weights));
        }

        var total = 0.0;
        var heaviest = 0.0;
        var mean = 0.0;

        for (var chain = 0; chain < chains.Count; chain++)
        {
            for (var i = 0; i < chains[chain].Length; i++)
            {
                var weight = weights[chain][i];

                if (!(weight >= 0))
                {
                    throw new ArgumentOutOfRangeException(nameof(weights), weight, "A weight cannot be negative.");
                }

                // A draw without weight is skipped, not multiplied by zero: it may not be a number.
                if (weight > 0)
                {
                    total += weight;
                    heaviest = Math.Max(heaviest, weight);
                    mean += weight * chains[chain][i];
                }
            }
        }

        mean /= total;

        if (!double.IsFinite(mean))
        {
            // No draw has weight, a weight is infinite, or a draw with weight is not a number.
            return double.NaN;
        }

        if (heaviest == total)
        {
            // One draw has all the weight, as far as a double can tell. The products below would all be zero or
            // rounding error, and they would say nothing.
            return 1;
        }

        var products = new double[chains.Count][];
        var variance = 0.0;
        var squares = 0.0;
        var count = 0;

        for (var chain = 0; chain < chains.Count; chain++)
        {
            products[chain] = new double[chains[chain].Length];
            count += products[chain].Length;

            for (var i = 0; i < products[chain].Length; i++)
            {
                if (weights[chain][i] > 0)
                {
                    var fromMean = chains[chain][i] - mean;
                    var product = weights[chain][i] / total * fromMean;
                    products[chain][i] = product;
                    variance += product * fromMean;
                    squares += product * product;
                }
            }
        }

        // If successive draws were independent, the variance of the weighted mean would be the sum of the squared
        // products, so the draws would be worth variance / squares equal draws. The heaviest draw sets the limit.
        var share = heaviest / total;
        var worth = Math.Min(variance / squares, 1 / (share * share));

        // Successive products are correlated as the draws are, which changes the variance of their sum by
        // count / (their effective sample size).
        return worth * EffectiveSampleSize(products) / count;
    }

    /// <summary>The average variance within chains, and an estimate of the total that includes their differences.</summary>
    private static (double Within, double Total) Variances(List<double[]> chains)
    {
        double draws = chains[0].Length;
        var within = chains.Average(Statistics.Variance);
        var means = chains.Select(static x => TensorPrimitives.Average<double>(x)).ToArray();
        return (within, (within * (draws - 1) / draws) + Statistics.Variance(means));
    }

    /// <summary>Halves each chain, so that a chain that is still drifting disagrees with itself.</summary>
    private static List<double[]>? Split(IReadOnlyList<double[]> chains)
    {
        ArgumentNullException.ThrowIfNull(chains);
        ArgumentOutOfRangeException.ThrowIfZero(chains.Count, nameof(chains));
        var draws = chains[0].Length;

        if (chains.Any(chain => chain.Length != draws))
        {
            throw new ArgumentException("Every chain must have the same number of draws.", nameof(chains));
        }

        if (draws < MinimumDraws || chains.Any(static chain => !chain.All(double.IsFinite)))
        {
            return null;
        }

        var half = draws / 2;
        return [.. chains.SelectMany(chain => new[] { chain[..half], chain[^half..] })];
    }
}
