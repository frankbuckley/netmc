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
