using System.Numerics.Tensors;

namespace NetMC;

internal static class Statistics
{
    /// <summary>The sample variance, with n - 1 as the divisor.</summary>
    public static double Variance(double[] values) => MeanAndVariance(values).Variance;

    /// <summary>The sample mean and variance, measured relative to a draw to preserve small differences.</summary>
    public static (double Mean, double Variance) MeanAndVariance(ReadOnlySpan<double> values)
    {
        var origin = values[values.Length / 2];
        var offset = 0.0;

        foreach (var value in values)
        {
            offset += value - origin;
        }

        offset /= values.Length;
        var squares = 0.0;

        foreach (var value in values)
        {
            var difference = (value - origin) - offset;
            squares += difference * difference;
        }

        return (origin + offset, squares / (values.Length - 1));
    }

    /// <summary>A quantile by linear interpolation, the default in NumPy and R.</summary>
    public static double Quantile(double[] sorted, double probability)
    {
        var position = probability * (sorted.Length - 1);
        var below = (int)position;
        var above = Math.Min(below + 1, sorted.Length - 1);
        return double.Lerp(sorted[below], sorted[above], position - below);
    }

    /// <summary>The mean and variance of values whose weights add up to 1.</summary>
    /// <remarks>
    /// Uses the reliability-weight correction of the GNU Scientific Library's <c>gsl_stats_wvariance</c>.
    /// Equal weights give <see cref="Variance"/>.
    /// </remarks>
    public static (double Mean, double Variance) WeightedMeanAndVariance(
        ReadOnlySpan<double> values, ReadOnlySpan<double> weights)
    {
        var origin = values[TensorPrimitives.IndexOfMax<double>(weights)];
        var offset = 0.0;
        var total = 0.0;
        var pairs = 0.0;

        // Without weight a value may be undefined. Skip it even if it is the first in the array.
        // The correction (Σw)² - Σw² loses precision when one weight dominates. Sum 2 Σᵢ<ⱼ wᵢ wⱼ instead.
        for (var i = 0; i < values.Length; i++)
        {
            if (weights[i] > 0)
            {
                offset += weights[i] * (values[i] - origin);
                pairs += weights[i] * total;
                total += weights[i];
            }
        }

        offset /= total;
        var squares = 0.0;

        for (var i = 0; i < values.Length; i++)
        {
            if (weights[i] > 0)
            {
                var difference = (values[i] - origin) - offset;
                squares += weights[i] * difference * difference;
            }
        }

        return (origin + offset, total * squares / (2 * pairs));
    }

    /// <summary>
    /// The lowest value at which the accumulated weights reach the given share of their total.
    /// </summary>
    /// <remarks>NumPy calls this method "inverted_cdf". It is the one NumPy offers for weighted values.</remarks>
    /// <param name="sorted">The values, lowest first.</param>
    /// <param name="weights">The weight of each value, in the same order.</param>
    /// <param name="probability">The share of the total weight, above 0 and up to 1.</param>
    public static double WeightedQuantile(double[] sorted, double[] weights, double probability)
    {
        var total = 0.0;

        foreach (var weight in weights)
        {
            total += weight;
        }

        var soFar = 0.0;
        var last = double.NaN;

        for (var i = 0; i < sorted.Length; i++)
        {
            if (!(weights[i] > 0))
            {
                continue;
            }

            soFar += weights[i];
            last = sorted[i];

            // At 100% a tiny last weight can disappear from the running total.
            if (probability < 1 && soFar / total >= probability)
            {
                break;
            }
        }

        return last;
    }
}
