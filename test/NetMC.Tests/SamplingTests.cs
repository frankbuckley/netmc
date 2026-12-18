using static NetMC.Functions;

namespace NetMC.Tests;

/// <summary>Samples posteriors whose exact answers are known. Seeds are fixed, so a result does not vary.</summary>
public class SamplingTests
{
    /// <summary>
    /// How many standard errors a sampled mean may be from the exact one. A correct sampler would exceed it by chance
    /// about once in 16,000 means.
    /// </summary>
    private const double Tolerance = 4;

    [Fact]
    public void Normal_mean_with_known_spread_has_the_exact_posterior()
    {
        double[] y = [4.1, 5.3, 6.2, 4.8, 5.9];
        var model = new Model();
        var mean = model.Normal("mean", 0, 10);
        model.Normal("y", mean, 2, observed: y);

        var precision = (1 / 100.0) + (y.Length / 4.0);
        AssertPosterior(model.Sample(seed: 1)["mean"], y.Sum() / 4 / precision, Math.Sqrt(1 / precision));
    }

    [Fact]
    public void Probability_with_a_beta_prior_has_the_exact_posterior()
    {
        var model = new Model();
        var probability = model.Beta("probability", 2, 3);
        model.Binomial("successes", 20, probability, observed: 14);

        // The posterior is Beta(2 + 14, 3 + 6).
        AssertPosterior(model.Sample(seed: 2)["probability"], 16.0 / 25, Math.Sqrt(16.0 * 9 / (25 * 25 * 26)));
    }

    [Fact]
    public void Transformed_parameters_without_data_return_their_priors()
    {
        var model = new Model();
        model.HalfNormal("scale", 3);
        model.LogNormal("concentration", Math.Log(20), 0.5);
        model.Beta("probability", 2, 5);
        var posterior = model.Sample(draws: 2000, seed: 3);

        AssertPosterior(posterior["scale"], 3 * Math.Sqrt(2 / Math.PI), 3 * Math.Sqrt(1 - (2 / Math.PI)));
        var mean = 20 * Math.Exp(0.125);
        AssertPosterior(posterior["concentration"], mean, mean * Math.Sqrt(Math.Exp(0.25) - 1));
        AssertPosterior(posterior["probability"], 2.0 / 7, Math.Sqrt(10.0 / (49 * 8)));
    }

    [Fact]
    public void Warm_up_copes_with_parameters_on_very_different_scales()
    {
        var model = new Model();
        model.Normal("x", new double[] { 0, 5, -200 }, new double[] { 0.01, 1, 100 });
        var x = model.Sample(seed: 4)["x"];

        AssertPosterior(x, 0, 0.01, element: 0);
        AssertPosterior(x, 5, 1, element: 1);
        AssertPosterior(x, -200, 100, element: 2);
    }

    [Fact]
    public void Correlated_parameters_have_the_exact_posterior()
    {
        // y = x + noise makes x and y correlated at 1 / sqrt(1 + 0.3^2), about 0.96.
        var model = new Model();
        var x = model.Normal("x", 0, 1);
        model.Normal("y", x, 0.3);
        var posterior = model.Sample(seed: 5);

        AssertPosterior(posterior["x"], 0, 1);
        AssertPosterior(posterior["y"], 0, Math.Sqrt(1.09));
        var products = posterior["x"].Draws().Zip(posterior["y"].Draws(), (a, b) => a * b);
        Assert.Equal(1, products.Average(), 0.15);
    }

    [Fact]
    public void Groups_gather_their_own_observations()
    {
        int[] group = [0, 1, 1, 0, 2];
        double[] y = [1, 10, 12, 3, -5];
        var model = new Model();
        var mean = model.Normal("mean", 0, 100, new Dimension("group", 3));
        model.Normal("y", mean[group], 1, observed: y);
        var posterior = model.Sample(seed: 6)["mean"];

        AssertPosterior(posterior, 4 / 2.0001, Math.Sqrt(1 / 2.0001), element: 0);
        AssertPosterior(posterior, 22 / 2.0001, Math.Sqrt(1 / 2.0001), element: 1);
        AssertPosterior(posterior, -5 / 1.0001, Math.Sqrt(1 / 1.0001), element: 2);
    }

    [Fact]
    public void Deterministic_quantities_are_calculated_for_each_draw()
    {
        var model = new Model();
        var x = model.Normal("x", 0, 1);
        model.Deterministic("doubled", 2 * x);
        var posterior = model.Sample(draws: 50, tune: 50, seed: 7);

        Assert.Equal(posterior["x"].Draws().Select(value => 2 * value), posterior["doubled"].Draws());
    }

    [Fact]
    public void A_seed_repeats_the_draws_and_another_seed_does_not()
    {
        var model = new Model();
        model.Normal("x", 0, 1);

        var first = model.Sample(draws: 50, tune: 50, seed: 8)["x"].Draws();

        Assert.Equal(first, model.Sample(draws: 50, tune: 50, seed: 8)["x"].Draws());
        Assert.NotEqual(first, model.Sample(draws: 50, tune: 50, seed: 9)["x"].Draws());
    }

    [Fact]
    public void Chains_are_different()
    {
        var model = new Model();
        model.Normal("x", 0, 1);
        var chains = model.Sample(draws: 50, tune: 50, chains: 2, seed: 8)["x"].ByChain();

        Assert.NotEqual(chains[0], chains[1]);
    }

    /// <summary>Neal's funnel: its neck is too narrow for the step size that suits the rest of it.</summary>
    [Fact]
    public void Divergences_are_reported()
    {
        var model = new Model();
        var width = model.Normal("log width", 0, 3);
        model.Normal("x", 0, Exp(0.5 * width), new Dimension("x", 9));

        Assert.True(model.Sample(seed: 10).Divergences > 0);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(19)]
    [InlineData(20)]
    [InlineData(149)]
    [InlineData(150)]
    public void Any_length_of_warm_up_runs(int tune)
    {
        var model = new Model();
        model.Normal("x", 0, 1);

        Assert.All(model.Sample(draws: 20, tune: tune, seed: 11)["x"].Draws(), x => Assert.True(double.IsFinite(x)));
    }

    [Fact]
    public void Warm_up_windows_match_Stan()
    {
        var schedule = new WarmupSchedule(1000);

        Assert.Equal([100, 150, 250, 450, 950], Enumerable.Range(0, 1000).Where(schedule.EndsWindow).Select(i => i + 1));
        Assert.False(schedule.IsInWindow(74));
        Assert.True(schedule.IsInWindow(75));
        Assert.True(schedule.IsInWindow(949));
        Assert.False(schedule.IsInWindow(950));
    }

    [Fact]
    public void The_longest_warm_up_still_leaves_fifty_final_draws()
    {
        var schedule = new WarmupSchedule(int.MaxValue);

        Assert.True(schedule.EndsWindow(int.MaxValue - 51));
        Assert.False(schedule.IsInWindow(int.MaxValue - 50));
    }

    [Fact]
    public void A_full_trajectory_must_fit_the_step_counter()
    {
        var model = new Model();
        model.Normal("x", 0, 1);

        Assert.Throws<ArgumentOutOfRangeException>("maxTreeDepth", () => model.Sample(maxTreeDepth: 32));
    }

    [Fact]
    public void Cancelling_stops_sampling()
    {
        var model = new Model();
        model.Normal("x", 0, 1);

        Assert.ThrowsAny<OperationCanceledException>(
            () => model.Sample(cancellationToken: new CancellationToken(canceled: true)));
    }

    internal static void AssertPosterior(PosteriorVariable variable, double mean, double sd, int element = 0)
    {
        var summary = variable.Summary(element);
        var standardError = sd / Math.Sqrt(summary.EffectiveSampleSize);

        Assert.True(summary.EffectiveSampleSize > 400, $"The effective sample size is {summary.EffectiveSampleSize}.");
        Assert.True(summary.RHat < 1.02, $"R-hat is {summary.RHat}.");
        Assert.Equal(mean, summary.Mean, Tolerance * standardError);
        Assert.Equal(sd, summary.StandardDeviation, 0.1 * sd);
    }
}
