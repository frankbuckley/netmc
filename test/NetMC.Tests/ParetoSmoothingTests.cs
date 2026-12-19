namespace NetMC.Tests;

/// <summary>
/// Pareto smoothed importance sampling, compared with ArviZ and with tails whose shape is known.
/// </summary>
public class ParetoSmoothingTests
{
    /// <summary>
    /// ArviZ 1.3's psislw for the same numbers: Pareto k, and the smoothed log weights of five draws. In order these
    /// are the largest weight, the middle of the tail, the lowest in the tail, the largest below the tail, and the
    /// median. The last two are not smoothed, but normalising changes them.
    /// </summary>
    public static TheoryData<string, int, double, int, double, int[], double[]> ArviZResults => new()
    {
        {
            "Pareto 0.5", 1000, 1.0, 94, 0.5136794193685236, [986, 562, 138, 515, 304],
            [-3.7508127027149105, -6.060865466378338, -6.411063663492799, -6.413725273456539, -7.246564832773021]
        },
        {
            "Pareto 0.5", 1000, 0.3, 173, 0.5127675963651367, [986, 83, 921, 311, 304],
            [-3.7509057885667256, -6.366073467618316, -6.716184830973015, -6.717621091360465, -7.246770852258663]
        },
        {
            "Pareto 0.9", 100, 1.0, 20, 0.6442687070037892, [54, 49, 99, 10, 16],
            [-1.8532448603035132, -3.919126053034592, -4.518885646523961, -4.5417022368709645, -5.34715729930573]
        },
        {
            "Bounded", 4000, 1.0, 189, -1.673338884572903, [1291, 2477, 3663, 516, 1937],
            [-7.27697235852372, -7.280383149727301, -7.290243981374443, -7.29030772706416, -8.775414950729592]
        },
    };

    [Theory]
    [MemberData(nameof(ArviZResults))]
    public void Results_match_ArviZ(
        string tail, int draws, double relativeEfficiency, int tailLength, double paretoK, int[] draw, double[] expected)
    {
        var (logWeights, actualK) = ParetoSmoothing.Smooth(LogRatios(tail, draws), relativeEfficiency);

        Assert.Equal(tailLength, ParetoSmoothing.TailLength(draws, relativeEfficiency));
        Assert.Equal(paretoK, actualK, 1e-12);
        Assert.All(draw, (index, i) => Assert.Equal(expected[i], logWeights[index], 1e-12));
    }

    /// <summary>
    /// A weight of (1 - u)^-k, for u uniform between 0 and 1, has a Pareto tail of shape k. The ratios here are spread
    /// evenly over those quantiles, so they have none of the noise of random draws. ArviZ's estimates for them are
    /// 0.2094, 0.4960 and 0.7821.
    /// </summary>
    [Theory]
    [InlineData(0.2)]
    [InlineData(0.5)]
    [InlineData(0.8)]
    public void The_shape_of_a_known_tail_is_recovered(double shape)
    {
        double[] logRatios = [.. Quantiles(10_000).Select(u => -shape * Math.Log(1 - u))];

        Assert.Equal(shape, ParetoSmoothing.Smooth(logRatios).ParetoK, 0.03);
    }

    [Fact]
    public void Only_the_largest_weights_change()
    {
        var logRatios = LogRatios("Pareto 0.5", 1000);
        var logWeights = ParetoSmoothing.Smooth(logRatios).LogWeights;
        var reference = Array.IndexOf(logRatios, logRatios.Order().ElementAt(500));
        var changes = logRatios.Select((logRatio, i) =>
            (logWeights[i] - logWeights[reference]) - (logRatio - logRatios[reference])).ToArray();

        Assert.Equal(94, changes.Count(static change => Math.Abs(change) > 1e-12));
        Assert.Equal(1, logWeights.Sum(Math.Exp), 1e-14);
    }

    [Fact]
    public void Smoothing_keeps_the_order_of_the_weights_and_lowers_none_above_the_largest()
    {
        var logRatios = LogRatios("Pareto 0.9", 100);
        var logWeights = ParetoSmoothing.Smooth(logRatios).LogWeights;
        var order = Enumerable.Range(0, logRatios.Length).OrderBy(i => logRatios[i]).ToArray();
        var lowest = order[0];

        Assert.All(order.Skip(1), (i, rank) => Assert.True(logWeights[i] >= logWeights[order[rank]]));
        Assert.All(order, i => Assert.True(
            logWeights[i] - logWeights[lowest] <= logRatios.Max() - logRatios[lowest] + 1e-12));
    }

    [Fact]
    public void Too_few_draws_cannot_be_judged_and_are_left_alone()
    {
        double[] logRatios = [.. Enumerable.Range(0, 24).Select(static i => Math.Sin(i))];
        var (logWeights, paretoK) = ParetoSmoothing.Smooth(logRatios);
        var total = Math.Log(logRatios.Sum(Math.Exp));

        Assert.Equal(double.PositiveInfinity, paretoK);
        Assert.All(logWeights, (logWeight, i) => Assert.Equal(logRatios[i] - total, logWeight, 1e-14));
        Assert.True(double.IsFinite(ParetoSmoothing.Smooth([.. logRatios, 0]).ParetoK));
    }

    /// <summary>The worst case: the fit has nothing to work with, and the diagnostic must say so.</summary>
    [Fact]
    public void One_draw_with_nearly_all_the_weight_cannot_be_trusted()
    {
        double[] logRatios = [0, .. Enumerable.Repeat(-1e10, 999)];
        var (logWeights, paretoK) = ParetoSmoothing.Smooth(logRatios);

        Assert.Equal(double.PositiveInfinity, paretoK);
        Assert.Equal(0, logWeights[0]);
    }

    [Fact]
    public void Equal_largest_weights_have_no_tail_to_smooth()
    {
        double[] logRatios = [.. Enumerable.Repeat(0.0, 300), .. LogRatios("Bounded", 700).Select(static x => x - 8)];
        var (logWeights, paretoK) = ParetoSmoothing.Smooth(logRatios);
        var total = Math.Log(logRatios.Sum(Math.Exp));

        Assert.Equal(double.NegativeInfinity, paretoK);
        Assert.All(logWeights, (logWeight, i) => Assert.Equal(logRatios[i] - total, logWeight, 1e-14));
    }

    [Fact]
    public void A_draw_without_weight_keeps_none()
    {
        double[] logRatios = [.. LogRatios("Pareto 0.5", 900), .. Enumerable.Repeat(double.NegativeInfinity, 100)];
        var (logWeights, paretoK) = ParetoSmoothing.Smooth(logRatios);

        Assert.True(double.IsFinite(paretoK));
        Assert.All(logWeights.Take(900), static logWeight => Assert.True(double.IsFinite(logWeight)));
        Assert.All(logWeights.Skip(900), static logWeight => Assert.Equal(double.NegativeInfinity, logWeight));
    }

    /// <summary>
    /// Only 160 of 4,000 draws carry any weight, fewer than the tail of 189 needs. A fit would give the others the
    /// weights of their ranks, as though the new data allowed them. A weight that underflows to zero counts as none.
    /// </summary>
    [Theory]
    [InlineData(double.NegativeInfinity)]
    [InlineData(-1e4)]
    public void Too_few_draws_with_weight_to_fill_the_tail_cannot_be_judged(double withoutWeight)
    {
        double[] logRatios = [.. LogRatios("Pareto 0.5", 160), .. Enumerable.Repeat(withoutWeight, 3840)];
        var (logWeights, paretoK) = ParetoSmoothing.Smooth(logRatios);
        var total = Math.Log(logRatios.Take(160).Sum(Math.Exp));

        Assert.Equal(189, ParetoSmoothing.TailLength(logRatios.Length, 1));
        Assert.Equal(double.PositiveInfinity, paretoK);
        Assert.All(logWeights.Take(160), (logWeight, i) => Assert.Equal(logRatios[i] - total, logWeight, 1e-14));
        Assert.All(logWeights.Skip(160), static logWeight => Assert.Equal(0, Math.Exp(logWeight)));
    }

    [Fact]
    public void Weights_that_cannot_be_smoothed_are_rejected()
    {
        Assert.Throws<ArgumentException>(() => ParetoSmoothing.Smooth(ReadOnlySpan<double>.Empty));
        Assert.Throws<ArgumentException>(() => ParetoSmoothing.Smooth([0, double.NaN]));
        Assert.Throws<ArgumentException>(() => ParetoSmoothing.Smooth([0, double.PositiveInfinity]));
        Assert.Throws<ArgumentException>(() => ParetoSmoothing.Smooth([double.NegativeInfinity]));
        Assert.Throws<ArgumentOutOfRangeException>(() => ParetoSmoothing.Smooth([0], relativeEfficiency: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ParetoSmoothing.Smooth([0], double.NaN));
    }

    [Theory]
    [InlineData(100, 0.5)]
    [InlineData(1000, 2.0 / 3)]
    [InlineData(10_000, 0.7)]
    public void The_threshold_rises_with_the_number_of_draws_to_at_most_0_7(long draws, double threshold) =>
        Assert.Equal(threshold, ParetoSmoothing.Threshold(draws), 1e-15);

    /// <summary>The tail is 3 √(S / r) when S r exceeds 225, and S / 5 otherwise. The two agree at 225.</summary>
    [Theory]
    [InlineData(24, 1, 4)]
    [InlineData(225, 1, 45)]
    [InlineData(226, 1, 45)]
    [InlineData(10_000, 1, 300)]
    [InlineData(10_000, 0.25, 600)]
    [InlineData(10_000, 0.01, 2000)]
    public void The_tail_is_longer_for_correlated_draws(int draws, double relativeEfficiency, int tailLength) =>
        Assert.Equal(tailLength, ParetoSmoothing.TailLength(draws, relativeEfficiency));

    /// <summary>The same numbers as the Python that produced the reference values.</summary>
    private static double[] LogRatios(string tail, int draws)
    {
        // An arbitrary constant, which smoothing must ignore.
        const double Constant = 7;

        return [.. Quantiles(draws).Select(u => Constant + tail switch
        {
            "Pareto 0.5" => -0.5 * SpecialFunctions.LogOnePlus(-u),
            "Pareto 0.9" => -0.9 * SpecialFunctions.LogOnePlus(-u),
            "Bounded" => -1.5 * ((4 * u) - 2) * ((4 * u) - 2),
            _ => throw new ArgumentOutOfRangeException(nameof(tail)),
        })];
    }

    /// <summary>
    /// The fractional parts of i times the golden ratio, for i from 1. They fill the interval from 0 to 1 evenly, in
    /// an order that looks random, and Python reproduces them exactly.
    /// </summary>
    private static double[] Quantiles(int count) =>
        [.. Enumerable.Range(1, count).Select(static i => (i * 0.6180339887498949) % 1.0)];
}
