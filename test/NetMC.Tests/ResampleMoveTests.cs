using static NetMC.Functions;
using static NetMC.Tests.UpdateTests;

namespace NetMC.Tests;

/// <summary>
/// Updates whose weights are too uneven to trust, so that the update resamples and moves the draws. Each test first
/// checks that the weights alone would fail, then compares the moved draws with exact answers or with fitting again.
/// </summary>
public class ResampleMoveTests
{
    /// <summary>
    /// The fit says that m is Normal(0, 1). A new member has a level of Normal(m, 1), and y = 2.5 is that level with a
    /// standard deviation of 0.001. Of the 100,000 levels drawn from their prior, about 15 are near enough to 2.5 to
    /// count.
    /// </summary>
    [Fact]
    public void Data_that_pins_down_a_new_parameter_gives_the_exact_posterior()
    {
        var model = PreciseLevel(Fit(static random => random.NextNormal()));
        Assert.False(model.Update(seed: 1, moves: 0).HasReliableWeights);

        var updated = model.Update(seed: 1);

        // Before the data the level is Normal(0, sqrt 2), so its precision goes from 1/2 to 1/2 + 1/0.001^2.
        var precision = 0.5 + 1e6;
        var level = 2.5e6 / precision;
        AssertUpdated(updated["level"], level, Math.Sqrt(1 / precision));

        // Given the level, m is Normal(level / 2, sqrt(1/2)).
        AssertUpdated(updated["m"], level / 2, Math.Sqrt(0.5 + (0.25 / precision)));
    }

    /// <summary>
    /// None of 1,000 trials succeeds. A Beta(2, 3) prior puts about 1 draw in 10,000 below the values that this
    /// allows, and the posterior is Beta(2, 1003). Near 0 the prior matters, so this checks the prior and the
    /// unbounded scale of a probability, as well as the moves.
    /// </summary>
    [Fact]
    public void An_event_that_never_happens_gives_the_exact_beta_posterior()
    {
        var model = new Model(Fit(static random => random.NextNormal()));
        var probability = model.Beta("probability", 2, 3);
        model.Binomial("successes", 1000, probability, observed: 0);
        Assert.False(model.Update(seed: 1, moves: 0).HasReliableWeights);

        var updated = model.Update(seed: 1)["probability"];

        // SciPy gives the quantiles of Beta(2, 1003), and its density at each.
        AssertUpdated(updated, 2.0 / 1005, 0.0014050779299724205);
        AssertQuantile(updated.Summary(), 0.05, 0.0003540594387289051, density: 250.04026339300685);
        AssertQuantile(updated.Summary(), 0.95, 0.004716164224326641, density: 41.635932494789316);
    }

    /// <summary>
    /// Two hundred observations with a standard deviation near 0.001 make a HalfNormal(1) prior put about 15 of 100,000
    /// draws where the data allow. SciPy integrates the posterior. This checks the unbounded scale of a positive value.
    /// </summary>
    [Fact]
    public void Precise_data_gives_the_exact_posterior_of_a_new_standard_deviation()
    {
        double[] y = [.. Enumerable.Range(0, 200).Select(static i => 0.001 * Math.Sqrt(2) * Math.Sin(1.3 * i))];
        var model = new Model(Fit(static random => random.NextNormal()));
        var sd = model.HalfNormal("sd", 1);
        model.Normal("y", 0, sd, observed: y);
        Assert.False(model.Update(seed: 1, moves: 0).HasReliableWeights);

        AssertUpdated(model.Update(seed: 1)["sd"], 0.0010054812926668575, 5.068746524444379e-05);
    }

    /// <summary>
    /// The strongest check: an update with a large new group and a fit with all nine groups should describe the same
    /// posterior. The new group is centred, as <see cref="ResampleMove"/> explains, so that the fitted values can move.
    /// </summary>
    [Fact]
    public void Moving_the_draws_for_a_large_new_group_matches_fitting_again()
    {
        int[] trials = [12, 45, 8, 110, 30, 22, 64, 5];
        int[] successes = [3, 21, 1, 62, 9, 14, 25, 4];

        // Moved draws of average and spread can be no more precise than the fit's draws, reweighted for the new group.
        // Twice the usual draws leave room above the 400 effective draws that the comparison needs.
        var fit = Groups(trials, successes).Sample(draws: 2000, targetAccept: 0.95, seed: 1);

        var ninth = new Model(fit);
        var average = ninth.Deterministic("average", ninth.Fitted("average"));
        var spread = ninth.Deterministic("spread", ninth.Fitted("spread"));
        var rate = ninth.Deterministic("rate", Sigmoid(ninth.Normal("logit", average, spread)));
        ninth.Binomial("successes", 100_000, rate, observed: 15_000);
        Assert.False(ninth.Update(seed: 1, moves: 0).HasReliableWeights);

        var updated = ninth.Update(seed: 1);
        var refit = Groups([.. trials, 100_000], [.. successes, 15_000]).Sample(targetAccept: 0.95, seed: 2);

        AssertSame(refit["rate"].Summary(8), updated["rate"].Summary());
        AssertSame(refit["average"].Summary(), updated["average"].Summary());
        AssertSame(refit["spread"].Summary(), updated["spread"].Summary());
    }

    [Fact]
    public void Moved_draws_count_the_same_and_the_table_says_they_were_moved()
    {
        var updated = PreciseLevel(Fit(static random => random.NextNormal())).Update(seed: 1);

        Assert.Equal(10, updated.Moves);
        Assert.False(updated.IsWeighted);
        Assert.Null(updated.LogWeights);
        Assert.True(double.IsNaN(updated.ParetoK));
        Assert.Equal(1, updated.Updates);

        var table = updated.ToString();
        Assert.Contains("4 chains of 25000 draws, resampled and moved 10 times", table, StringComparison.Ordinal);
        Assert.DoesNotContain("Fit again", table, StringComparison.Ordinal);
    }

    [Fact]
    public void Without_moves_the_uneven_weights_are_kept_with_their_warning()
    {
        var updated = PreciseLevel(Fit(static random => random.NextNormal())).Update(seed: 1, moves: 0);

        Assert.Equal(0, updated.Moves);
        Assert.True(updated.IsWeighted);
        Assert.Contains("Fit again with all the data.", updated.ToString(), StringComparison.Ordinal);
        var model = PreciseLevel(Fit(static random => random.NextNormal(), draws: 50));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Update(moves: -1));
    }

    [Fact]
    public void A_seed_repeats_the_moves_and_another_seed_does_not()
    {
        var model = PreciseLevel(Fit(static random => random.NextNormal(), draws: 500));

        var first = model.Update(seed: 1);
        var again = model.Update(seed: 1);
        var other = model.Update(seed: 2);

        Assert.Equal(first["level"].Draws(), again["level"].Draws());
        Assert.Equal(first["m"].Draws(), again["m"].Draws());
        Assert.NotEqual(first["level"].Draws(), other["level"].Draws());
    }

    /// <summary>
    /// Moved draws are a posterior like any other. A second observation of the level, 2.501 with the same standard
    /// deviation, raises its precision by another 1/0.001^2.
    /// </summary>
    [Fact]
    public void Moved_draws_can_be_updated_again()
    {
        var moved = PreciseLevel(Fit(static random => random.NextNormal())).Update(seed: 1);
        Assert.Equal(10, moved.Moves);

        var model = new Model(moved);
        model.Deterministic("m", model.Fitted("m"));
        model.Normal("y", model.Deterministic("level", model.Fitted("level")), 0.001, observed: 2.501);
        var updated = model.Update(seed: 1);

        Assert.True(updated.HasReliableWeights, $"Pareto k is {updated.ParetoK}.");
        var precision = 0.5 + 2e6;
        var level = (2.5 + 2.501) * 1e6 / precision;
        AssertUpdated(updated["level"], level, Math.Sqrt(1 / precision));
        AssertUpdated(updated["m"], level / 2, Math.Sqrt(0.5 + (0.25 / precision)));
    }

    [Fact]
    public void Systematic_resampling_copies_each_draw_as_often_as_its_weight_says_give_or_take_one()
    {
        double[] weights = [0.05, 0.3, 0, 0.15, 0.25, 0.025, 0.225];
        double[] logWeights = [.. weights.Select(static weight => Math.Log(weight))];

        for (ulong seed = 0; seed < 200; seed++)
        {
            var copied = ResampleMove.Systematic(logWeights, new RandomSource(seed, stream: 0))!;

            Assert.Equal(weights.Length, copied.Length);
            Assert.Equal(copied.Order(), copied);

            for (var draw = 0; draw < weights.Length; draw++)
            {
                var expected = weights[draw] * weights.Length;
                var count = copied.Count(index => index == draw);
                Assert.InRange(count, Math.Floor(expected), Math.Ceiling(expected));
            }
        }
    }

    [Fact]
    public void Systematic_resampling_needs_a_draw_with_weight()
    {
        double[] logWeights = [double.NegativeInfinity, double.NegativeInfinity];

        Assert.Null(ResampleMove.Systematic(logWeights, new RandomSource(1, stream: 0)));
    }

    /// <summary>A new level, and data about it so precise that its weights are too uneven to trust.</summary>
    private static Model PreciseLevel(Posterior fit)
    {
        var model = new Model(fit);
        var m = model.Deterministic("m", model.Fitted("m"));
        var level = model.Normal("level", m, 1);
        model.Normal("y", level, 0.001, observed: 2.5);
        return model;
    }
}
