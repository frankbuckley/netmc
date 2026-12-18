using System.Numerics.Tensors;

namespace NetMC;

/// <summary>Checks on whether chains have converged, and how much information their draws carry.</summary>
/// <remarks>
/// The unweighted diagnostics follow Vehtari et al. (2021), https://doi.org/10.1214/20-BA1221, without the rank
/// normalisation that the paper adds for heavy-tailed quantities. They return NaN for fewer than four draws per
/// chain, a non-finite draw or a quantity with no variation.
/// </remarks>
public static class ChainDiagnostics
{
    private const int MinimumDraws = 4;

    /// <summary>
    /// Compares the variation between chains with the variation within them. Values above about 1.01 suggest the
    /// chains have not settled on the same distribution.
    /// </summary>
    /// <param name="chains">The draws of one quantity from each chain, all the same length.</param>
    public static double SplitRHat(IReadOnlyList<double[]> chains) =>
        Evaluate(chains, includeEffectiveSampleSize: false).RHat;

    /// <summary>
    /// The number of independent draws that would estimate the mean as precisely as these do. Successive draws are
    /// correlated, so it is usually lower than the number of draws.
    /// </summary>
    /// <param name="chains">The draws of one quantity from each chain, all the same length.</param>
    public static double EffectiveSampleSize(IReadOnlyList<double[]> chains) => Evaluate(chains).EffectiveSampleSize;

    /// <summary>Both diagnostics use the same split chains and estimates of variance.</summary>
    internal static (double EffectiveSampleSize, double RHat) Evaluate(
        IReadOnlyList<double[]> chains, bool includeEffectiveSampleSize = true)
    {
        var length = DrawsPerChain(chains);
        if (length < MinimumDraws || chains.Any(static chain =>
            chain.AsSpan().ContainsAnyExceptInRange(double.MinValue, double.MaxValue)))
        {
            return (double.NaN, double.NaN);
        }

        // A chain that is still drifting disagrees with itself. For odd lengths omit the middle draw.
        var draws = length / 2;
        var centred = new double[checked(2 * chains.Count)][];
        var means = new double[centred.Length];
        var squares = 0.0;
        var origin = chains[0][0];

        for (var i = 0; i < centred.Length; i++)
        {
            var start = i % 2 == 0 ? 0 : length - draws;
            var half = chains[i / 2].AsSpan(start, draws);
            var values = new double[draws];
            centred[i] = values;

            // Centre each half relative to its first draw so constant halves have exactly zero variance.
            // Compare the means relative to a common origin to preserve small differences.
            TensorPrimitives.Subtract(half, half[0], values);
            var offset = TensorPrimitives.Average<double>(values);
            means[i] = (half[0] - origin) + offset;
            TensorPrimitives.Subtract(values, offset, values);
            squares += TensorPrimitives.Dot<double>(values, values);
        }

        // The total variance includes the variation between chain means.
        var within = squares / centred.Length / (draws - 1);
        var total = (within * (draws - 1) / draws) + Statistics.Variance(means);
        var effectiveSampleSize = includeEffectiveSampleSize && total > 0 && double.IsFinite(total)
            ? EstimateSize(centred, within, total)
            : double.NaN;
        return (effectiveSampleSize, Math.Sqrt(total / within));
    }

    private static double EstimateSize(double[][] centred, double within, double total)
    {
        var draws = centred[0].Length;

        // Geyer's initial monotone sequence uses positive, decreasing sums of adjacent autocorrelations.
        // Stop at the first non-positive pair because subsequent estimates are dominated by noise.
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

        var count = (double)centred.Length * draws;
        var correlationTime = Math.Max((2 * sumOfPairs) - 1 + remainder, 1 / Math.Log10(count));
        return count / correlationTime;

        double Autocorrelation(int lag)
        {
            var sum = 0.0;
            foreach (var chain in centred)
            {
                sum += TensorPrimitives.Dot<double>(chain.AsSpan(lag), chain.AsSpan(0, draws - lag));
            }

            var covariance = sum / centred.Length / draws;
            return 1 - ((within - covariance) / total);
        }
    }

    /// <summary>
    /// Estimates how many independent draws of equal weight would estimate the mean as precisely as the weighted draws.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A weighted mean is one average divided by another. Its error is close to the average of weight × (draw - mean),
    /// divided by the average weight. See Owen (2013), "Monte Carlo theory, methods and examples", section 9.2,
    /// https://artowen.su.domains/mc/. The effective sample size of those products allows for uneven weights and
    /// for correlation between successive draws. Equal weights give the unweighted result.
    /// </para>
    /// <para>
    /// A draw that dominates the weights sets the mean itself and appears to have almost no error. Section 9.3 of
    /// the book warns of this. For independent draws of equal variance, the heaviest draw alone contributes its
    /// squared share of the weight times that variance. We use 1 / share² as a conservative limit before adjusting
    /// for correlation. If one draw has all the weight the result is 1.
    /// </para>
    /// </remarks>
    /// <param name="chains">The draws of one quantity from each chain, all the same length.</param>
    /// <param name="weights">The weight of each draw, zero or more. They need not add up to 1.</param>
    public static double EffectiveSampleSize(IReadOnlyList<double[]> chains, IReadOnlyList<double[]> weights)
    {
        var draws = DrawsPerChain(chains);
        ArgumentNullException.ThrowIfNull(weights);

        if (weights.Count != chains.Count || weights.Any(chain => chain?.Length != draws))
        {
            throw new ArgumentException("Every draw must have a weight.", nameof(weights));
        }

        var heaviest = 0.0;
        var origin = 0.0;

        for (var chain = 0; chain < chains.Count; chain++)
        {
            var chainWeights = weights[chain];
            for (var i = 0; i < draws; i++)
            {
                var weight = chainWeights[i];

                if (!(weight >= 0))
                {
                    throw new ArgumentOutOfRangeException(nameof(weights), weight, "A weight cannot be negative or NaN.");
                }

                if (weight > heaviest)
                {
                    heaviest = weight;
                    origin = chains[chain][i];
                }
            }
        }

        // Work in units of the largest weight so even very large weights can be summed.
        // A draw without weight may be undefined, so skip it before taking differences.
        var total = 0.0;
        var offset = 0.0;

        for (var chain = 0; chain < chains.Count; chain++)
        {
            var values = chains[chain];
            var chainWeights = weights[chain];
            for (var i = 0; i < draws; i++)
            {
                if (chainWeights[i] > 0)
                {
                    var weight = chainWeights[i] / heaviest;
                    total += weight;
                    offset += weight * (values[i] - origin);
                }
            }
        }

        offset /= total;

        if (!double.IsFinite(offset))
        {
            // No draw has weight, a weight is infinite, or a draw with weight is not a number.
            return double.NaN;
        }

        if (total == 1)
        {
            // One draw has all the weight, as far as a double can tell. The products below would all be zero or
            // rounding error, and they would say nothing.
            return 1;
        }

        var products = new double[chains.Count][];
        var variance = 0.0;
        var squares = 0.0;

        for (var chain = 0; chain < chains.Count; chain++)
        {
            var values = chains[chain];
            var chainWeights = weights[chain];
            var result = new double[draws];
            products[chain] = result;

            for (var i = 0; i < draws; i++)
            {
                if (chainWeights[i] > 0)
                {
                    var fromMean = (values[i] - origin) - offset;
                    var product = chainWeights[i] / heaviest / total * fromMean;
                    result[i] = product;
                    variance += product * fromMean;
                    squares += product * product;
                }
            }
        }

        // If successive draws were independent, the variance of the weighted mean would be the sum of the squared
        // products, so the draws would be worth variance / squares equal draws. The heaviest draw sets the limit.
        var worth = Math.Min(variance / squares, total * total);

        // Successive products are correlated as the draws are, which changes the variance of their sum by
        // count / (their effective sample size).
        return worth * EffectiveSampleSize(products) / ((double)chains.Count * draws);
    }

    private static int DrawsPerChain(IReadOnlyList<double[]> chains)
    {
        ArgumentNullException.ThrowIfNull(chains);
        ArgumentOutOfRangeException.ThrowIfZero(chains.Count, nameof(chains));
        var draws = chains[0]?.Length ?? throw new ArgumentException("A chain cannot be null.", nameof(chains));

        if (chains.Any(chain => chain?.Length != draws))
        {
            throw new ArgumentException("Every chain must have the same number of draws.", nameof(chains));
        }

        return draws;
    }
}
