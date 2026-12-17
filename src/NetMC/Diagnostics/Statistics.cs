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
}
