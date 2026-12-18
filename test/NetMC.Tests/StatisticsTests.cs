namespace NetMC.Tests;

/// <summary>Checks summary statistics against NumPy and exact answers.</summary>
public class StatisticsTests
{
    private static readonly double[] s_values = [2.5, -1.0, 0.3, 4.2, 1.1, 0.3, -2.7, 3.3, 0.9, 1.8, 5.0, -0.4];
    private static readonly double[] s_weights = [0.7, 0.2, 1.5, 0.05, 2.2, 0.9, 0.01, 0.4, 3.1, 1.0, 0.0, 0.6];

    [Fact]
    public void The_median_of_opposite_extremes_is_zero() =>
        Assert.Equal(0, Statistics.Quantile([double.MinValue, double.MaxValue], 0.5));

    [Fact]
    public void The_last_positive_weight_sets_the_upper_endpoint_even_if_it_is_tiny() =>
        Assert.Equal(2, Statistics.WeightedQuantile([1, 2, 3], [1, 1e-20, 0], 1));

    [Fact]
    public void Rounding_the_mean_does_not_change_the_variance()
    {
        // Here 2^53 + 1 lies halfway between adjacent doubles. The two deviations are exactly -1 and 1.
        const double lower = 1L << 53;
        double[] values = [lower, lower + 2];

        Assert.Equal(2, Statistics.Variance(values));
        Assert.Equal(2, Statistics.WeightedMeanAndVariance(values, [0.5, 0.5]).Variance);
    }

    /// <summary>NumPy's <c>quantile(values, probability, weights=weights, method="inverted_cdf")</c>.</summary>
    [Theory]
    [InlineData(0.05, -0.4)]
    [InlineData(0.25, 0.3)]
    [InlineData(0.5, 0.9)]
    [InlineData(0.75, 1.1)]
    [InlineData(0.95, 2.5)]
    [InlineData(1, 4.2)]
    public void Weighted_quantiles_match_NumPy(double probability, double expected)
    {
        double[] values = [.. s_values];
        double[] weights = [.. s_weights];
        Array.Sort(values, weights);

        Assert.Equal(expected, Statistics.WeightedQuantile(values, weights, probability));
    }

    /// <summary>
    /// The weights of 1, 3, 2 and 2 reach exactly an eighth, a half and three quarters of their total. NumPy gives the
    /// value at which the share is reached, not the next one.
    /// </summary>
    [Theory]
    [InlineData(0.125, 1)]
    [InlineData(0.5, 2)]
    [InlineData(0.75, 3)]
    [InlineData(1, 4)]
    public void A_weighted_quantile_that_falls_on_a_boundary_takes_the_lower_value(double probability, double expected) =>
        Assert.Equal(expected, Statistics.WeightedQuantile([1, 2, 3, 4], [1, 3, 2, 2], probability));

    /// <summary>
    /// The mean is Σwx. The variance is Σw(x - mean)² / (1 - Σw²), for weights that add up to 1. Both were summed
    /// exactly in Python, and the variance agrees with the formula in the GNU Scientific Library's documentation.
    /// </summary>
    [Fact]
    public void The_weighted_mean_and_variance_match_the_formula()
    {
        var (mean, variance) = Statistics.WeightedMeanAndVariance(s_values, Normalised(s_weights));

        Assert.Equal(0.9890243902439024, mean, 1e-15);
        Assert.Equal(0.9273366959701508, variance, 1e-15);
    }

    [Fact]
    public void Equal_weights_give_the_ordinary_mean_and_variance()
    {
        var weights = Normalised([.. Enumerable.Repeat(3.0, s_values.Length)]);
        var (mean, variance) = Statistics.WeightedMeanAndVariance(s_values, weights);

        Assert.Equal(s_values.Average(), mean, 1e-15);
        Assert.Equal(Statistics.Variance(s_values), variance, 1e-14);
    }

    /// <summary>An update gives no weight to a draw that the data rules out, and its other quantities may not be numbers.</summary>
    [Fact]
    public void A_value_without_weight_is_ignored_even_if_it_is_not_a_number()
    {
        double[] values = [double.NaN, 1, 2, 3, double.PositiveInfinity];
        double[] weights = [0, 0.25, 0.5, 0.25, 0];
        var (mean, variance) = Statistics.WeightedMeanAndVariance(values, weights);

        // Sorting puts NaN first.
        Assert.Equal(2, mean);
        Assert.Equal(0.5 / (1 - 0.375), variance, 1e-15);
        Assert.Equal(1, Statistics.WeightedQuantile(values, weights, 0.05));
        Assert.Equal(3, Statistics.WeightedQuantile(values, weights, 1));
    }

    [Fact]
    public void One_value_with_all_the_weight_has_no_variance_to_estimate()
    {
        var (mean, variance) = Statistics.WeightedMeanAndVariance([4, 7], [0, 1]);

        Assert.Equal(7, mean);
        Assert.Equal(double.NaN, variance);
    }

    /// <summary>For two positive weights, cancelling their product gives (x - y)² / 2 for any ratio.</summary>
    [Theory]
    [InlineData(1, 1e-20)]
    [InlineData(1e-20, 1)]
    public void Two_values_have_the_same_sample_variance_even_if_one_dominates(double first, double second)
    {
        var (_, variance) = Statistics.WeightedMeanAndVariance([4, 7], [first, second]);

        Assert.Equal(4.5, variance, 1e-15);
    }

    private static double[] Normalised(double[] weights) => [.. weights.Select(weight => weight / weights.Sum())];
}
