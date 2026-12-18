using System.Numerics.Tensors;

namespace NetMC;

internal static class Statistics
{
    /// <summary>The sample variance, with n - 1 as the divisor.</summary>
    public static double Variance(double[] values)
    {
        var mean = TensorPrimitives.Average<double>(values);
        var sum = 0.0;

        foreach (var value in values)
        {
            sum += (value - mean) * (value - mean);
        }

        return sum / (values.Length - 1);
    }

    /// <summary>A quantile by linear interpolation, the default in NumPy and R.</summary>
    public static double Quantile(double[] sorted, double probability)
    {
        var position = probability * (sorted.Length - 1);
        var below = (int)position;
        var above = Math.Min(below + 1, sorted.Length - 1);
        return sorted[below] + ((position - below) * (sorted[above] - sorted[below]));
    }

    /// <summary>The mean and variance of values whose weights add up to 1.</summary>
    /// <remarks>
    /// The variance is the estimate without bias for weights that say how much each value counts, as the GNU Scientific
    /// Library's <c>gsl_stats_wvariance</c> calculates it. Equal weights give <see cref="Variance"/>.
    /// </remarks>
    public static (double Mean, double Variance) WeightedMeanAndVariance(
        ReadOnlySpan<double> values, ReadOnlySpan<double> weights)
    {
        var mean = 0.0;

        // A value without weight is skipped, not multiplied by zero: it may not be a number.
        for (var i = 0; i < values.Length; i++)
        {
            if (weights[i] > 0)
            {
                mean += weights[i] * values[i];
            }
        }

        var squares = 0.0;
        var squaredWeights = 0.0;

        for (var i = 0; i < values.Length; i++)
        {
            if (weights[i] > 0)
            {
                squares += weights[i] * (values[i] - mean) * (values[i] - mean);
                squaredWeights += weights[i] * weights[i];
            }
        }

        return (mean, squares / (1 - squaredWeights));
    }

    /// <summary>
    /// A quantile of weighted values: the lowest value at which the weights so far reach the given share of their total.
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

            if (soFar / total >= probability)
            {
                break;
            }
        }

        return last;
    }
}
