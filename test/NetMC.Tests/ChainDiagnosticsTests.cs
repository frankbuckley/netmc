namespace NetMC.Tests;

public class ChainDiagnosticsTests
{
    private const int Chains = 4;
    private const int Draws = 5000;

    [Fact]
    public void Independent_draws_count_in_full()
    {
        var chains = Autoregressive(correlation: 0);

        Assert.Equal(1, ChainDiagnostics.EffectiveSampleSize(chains) / (Chains * Draws), 0.1);
        Assert.Equal(1, ChainDiagnostics.SplitRHat(chains), 0.01);
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(0.9)]
    [InlineData(-0.5)]
    public void Correlated_draws_have_the_known_effective_sample_size(double correlation)
    {
        var chains = Autoregressive(correlation);
        var expected = Chains * Draws * (1 - correlation) / (1 + correlation);

        Assert.Equal(1, ChainDiagnostics.EffectiveSampleSize(chains) / expected, 0.15);
    }

    /// <summary>ArviZ's results for the same numbers, from its "mean" and "split" methods.</summary>
    [Theory]
    [InlineData(0.85, 49.230929027642716, 1.068487933497107)]
    [InlineData(0.8, 63.53921905066043, 1.04725821105696)]
    [InlineData(0.3, 200.15179237360772, 1.0029023837195477)]
    [InlineData(-0.6, 1040.823996531185, 0.9915535470783245)]
    public void Results_match_ArviZ(double carriedOver, double effectiveSampleSize, double rHat)
    {
        var chains = new double[4][];

        for (var chain = 0; chain < chains.Length; chain++)
        {
            // A simple generator that Python can reproduce exactly.
            var state = chain + 1L;
            var x = 0.0;
            chains[chain] = new double[100];

            for (var i = 0; i < 100; i++)
            {
                state = ((state * 1103515245) + 12345) % (1L << 31);
                x = (carriedOver * x) + ((double)state / (1L << 31)) - 0.5;
                chains[chain][i] = x;
            }
        }

        Assert.Equal(effectiveSampleSize, ChainDiagnostics.EffectiveSampleSize(chains), 1e-8);
        Assert.Equal(rHat, ChainDiagnostics.SplitRHat(chains), 1e-12);
    }

    [Fact]
    public void Chains_in_different_places_are_detected()
    {
        var chains = Autoregressive(correlation: 0);
        chains[0] = [.. chains[0].Select(x => x + 2)];

        Assert.True(ChainDiagnostics.SplitRHat(chains) > 1.2);
        Assert.True(ChainDiagnostics.EffectiveSampleSize(chains) < 20);
    }

    [Fact]
    public void Chains_that_drift_together_are_detected()
    {
        var chains = Autoregressive(correlation: 0).Select(chain => chain.Select((x, i) => x + (3.0 * i / Draws)).ToArray());

        Assert.True(ChainDiagnostics.SplitRHat([.. chains]) > 1.1);
    }

    [Fact]
    public void A_quantity_that_never_changes_has_no_diagnostics()
    {
        double[][] chains = [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]];

        Assert.Equal(double.NaN, ChainDiagnostics.EffectiveSampleSize(chains));
        Assert.Equal(double.NaN, ChainDiagnostics.SplitRHat(chains));
    }

    [Fact]
    public void Rounding_a_constant_does_not_create_variation()
    {
        // Rounding the average of three copies of 0.1 must not create variation in either half.
        double[][] chains = [[0.1, 0.1, 0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]];
        double[][] weights = [[1, 2, 1, 2, 1, 2], [2, 1, 2, 1, 2, 1]];

        Assert.Equal(double.NaN, ChainDiagnostics.EffectiveSampleSize(chains));
        Assert.Equal(double.NaN, ChainDiagnostics.EffectiveSampleSize(chains, weights));
        Assert.Equal(double.NaN, ChainDiagnostics.SplitRHat(chains));
    }

    [Fact]
    public void Chains_stuck_at_different_values_have_infinite_r_hat()
    {
        double[][] chains = [[0, 0, 0, 0, 0, 0], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]];

        Assert.Equal(double.PositiveInfinity, ChainDiagnostics.SplitRHat(chains));
    }

    [Fact]
    public void Overflowing_variance_cannot_look_like_a_large_effective_sample_size()
    {
        double[][] chains = [[1e200, -1e200, 1e200, -1e200]];

        Assert.Equal(double.NaN, ChainDiagnostics.EffectiveSampleSize(chains));
    }

    [Fact]
    public void Splitting_an_odd_length_chain_skips_the_middle_draw_and_preserves_the_input()
    {
        double[] chain = [1, 2, 3, 50, 4, 5, 6];

        Assert.Equal(ChainDiagnostics.Evaluate([[1, 2, 3, 4, 5, 6]]), ChainDiagnostics.Evaluate([chain]));
        Assert.Equal([1, 2, 3, 50, 4, 5, 6], chain);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void A_nonfinite_draw_invalidates_both_diagnostics(double value)
    {
        double[][] chains = [[1, 2, value, 3, 4]];
        Assert.Equal(double.NaN, ChainDiagnostics.SplitRHat(chains));
        Assert.Equal(double.NaN, ChainDiagnostics.EffectiveSampleSize(chains));
    }

    [Fact]
    public void Chains_of_different_lengths_are_rejected() =>
        Assert.Throws<ArgumentException>(() => ChainDiagnostics.SplitRHat([new double[10], new double[11]]));

    [Theory]
    [InlineData(0)]
    [InlineData(0.7)]
    public void Equal_weights_do_not_change_the_effective_sample_size(double correlation)
    {
        var chains = Autoregressive(correlation);
        var weights = EqualWeights(chains);

        Assert.Equal(
            1, ChainDiagnostics.EffectiveSampleSize(chains, weights) / ChainDiagnostics.EffectiveSampleSize(chains), 1e-9);
    }

    [Theory]
    [InlineData(double.MaxValue)]
    [InlineData(double.Epsilon)]
    public void The_scale_of_the_weights_does_not_change_effective_sample_size(double weight)
    {
        double[][] chains = [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.4, 0.2, 0.6, 0.5, 0.3, 0.1]];
        double[][] weights = [.. chains.Select(chain => Enumerable.Repeat(weight, chain.Length).ToArray())];

        var unweighted = ChainDiagnostics.EffectiveSampleSize(chains);
        Assert.Equal(unweighted, ChainDiagnostics.EffectiveSampleSize(chains, weights), 1e-12);
    }

    /// <summary>
    /// Draws from Normal(0, 2), weighted by the probability they give an observation of 1.5 with a standard deviation
    /// of 1. The weighted draws follow Normal(1.2, sqrt 0.8). For normal distributions the variance of a weighted mean
    /// has a closed form: here it is that of 0.8502 times as many independent draws from Normal(1.2, sqrt 0.8).
    /// </summary>
    [Fact]
    public void Weighted_independent_draws_have_the_known_effective_sample_size()
    {
        double[][] chains = [.. Autoregressive(correlation: 0).Select(static chain => chain.Select(static x => 2 * x).ToArray())];
        double[][] weights = [.. chains.Select(static chain =>
            chain.Select(static x => Math.Exp(-0.5 * (1.5 - x) * (1.5 - x))).ToArray())];

        Assert.Equal(0.8502203974271352, ChainDiagnostics.EffectiveSampleSize(chains, weights) / (Chains * Draws), 0.085);
    }

    /// <summary>An update repeats each draw of the fit. Five copies of a draw say no more than one.</summary>
    [Fact]
    public void Copies_of_a_draw_do_not_count_as_independent()
    {
        var chains = Autoregressive(correlation: 0);
        double[][] copied = [.. chains.Select(static chain => chain.SelectMany(static x => Enumerable.Repeat(x, 5)).ToArray())];

        Assert.Equal(1, ChainDiagnostics.EffectiveSampleSize(copied, EqualWeights(copied)) / (Chains * Draws), 0.15);
    }

    /// <summary>
    /// One draw has a share of the weight, and the others divide the rest equally. The weighted mean of independent
    /// draws with one variance is as precise as the mean of (Σw)² / Σw² draws of equal weight: Owen (2013), equation
    /// 9.13. Measured from the weighted mean alone, the heavy draw would seem to have almost no error.
    /// </summary>
    [Theory]
    [InlineData(0.5)]
    [InlineData(0.9)]
    [InlineData(0.999)]
    [InlineData(1 - 1e-9)]
    public void A_draw_with_most_of_the_weight_limits_the_effective_sample_size(double share)
    {
        var chains = Autoregressive(correlation: 0);
        var others = (Chains * Draws) - 1;
        double[][] weights = [.. chains.Select(chain => Enumerable.Repeat((1 - share) / others, chain.Length).ToArray())];
        weights[2][1234] = share;
        var expected = 1 / ((share * share) + ((1 - share) * (1 - share) / others));

        Assert.Equal(1, ChainDiagnostics.EffectiveSampleSize(chains, weights) / expected, 0.05);
    }

    /// <summary>The second weight, if any, is too small to change the total of the weights.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1e-20)]
    [InlineData(double.Epsilon)]
    public void A_draw_with_all_the_weight_is_worth_one_draw(double weightOfAnother)
    {
        var chains = Autoregressive(correlation: 0);
        double[][] weights = [.. chains.Select(static chain => new double[chain.Length])];
        weights[1][10] = 1;
        weights[3][40] = weightOfAnother;

        Assert.Equal(1, ChainDiagnostics.EffectiveSampleSize(chains, weights));
    }

    [Fact]
    public void A_draw_without_weight_is_ignored_even_if_it_is_not_a_number()
    {
        var chains = Autoregressive(correlation: 0);
        double[][] weights = [.. chains.Select(static chain => chain.Select(static (_, i) => i % 3 == 0 ? 0.0 : 1.0).ToArray())];
        var expected = ChainDiagnostics.EffectiveSampleSize(chains, weights);
        double[][] withGaps = [.. chains.Select(static chain => chain.Select(static (x, i) => i % 3 == 0 ? double.NaN : x).ToArray())];

        Assert.True(expected > 0.5 * Chains * Draws);
        Assert.Equal(expected, ChainDiagnostics.EffectiveSampleSize(withGaps, weights));
    }

    [Fact]
    public void Draws_with_no_weight_at_all_have_no_effective_sample_size()
    {
        double[][] chains = [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]];

        Assert.Equal(double.NaN, ChainDiagnostics.EffectiveSampleSize(chains, [new double[5], new double[5]]));
    }

    [Fact]
    public void Weights_that_do_not_fit_the_draws_are_rejected()
    {
        double[][] chains = [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]];

        Assert.Throws<ArgumentException>(() => ChainDiagnostics.EffectiveSampleSize(chains, [new double[5]]));
        Assert.Throws<ArgumentException>(
            () => ChainDiagnostics.EffectiveSampleSize(chains, [new double[5], new double[4]]));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => ChainDiagnostics.EffectiveSampleSize(chains, [[1, 1, 1, 1, 1], [1, -1, 1, 1, 1]]));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => ChainDiagnostics.EffectiveSampleSize(chains, [[1, 1, 1, 1, 1], [1, double.NaN, 1, 1, 1]]));
    }

    private static double[][] EqualWeights(double[][] chains) =>
        [.. chains.Select(static chain => Enumerable.Repeat(2.5, chain.Length).ToArray())];

    /// <summary>Chains in which each draw is correlated with the last, with a standard normal distribution.</summary>
    private static double[][] Autoregressive(double correlation)
    {
        var chains = new double[Chains][];

        for (var chain = 0; chain < Chains; chain++)
        {
            var random = new RandomSource(seed: 1, stream: (ulong)chain);
            var draws = new double[Draws];
            draws[0] = random.NextNormal();

            for (var i = 1; i < Draws; i++)
            {
                draws[i] = (correlation * draws[i - 1]) + (Math.Sqrt(1 - (correlation * correlation)) * random.NextNormal());
            }

            chains[chain] = draws;
        }

        return chains;
    }
}
