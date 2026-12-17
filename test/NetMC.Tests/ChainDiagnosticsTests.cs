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
    public void Chains_of_different_lengths_are_rejected() =>
        Assert.Throws<ArgumentException>(() => ChainDiagnostics.SplitRHat([new double[10], new double[11]]));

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
