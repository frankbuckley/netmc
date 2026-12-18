using System.Globalization;
using static NetMC.Functions;

namespace NetMC.Tests;

/// <summary>
/// Updates a fit for new parameters and data, and compares the result with exact answers and with fitting again.
/// Most fits here are exact, independent draws, so that a failure points at the update and not at NUTS.
/// </summary>
public class UpdateTests
{
    /// <summary>How many standard errors an estimate may be from the exact answer. See <see cref="SamplingTests"/>.</summary>
    private const double Tolerance = 4;

    [Fact]
    public void Data_about_a_fitted_value_gives_the_exact_posterior()
    {
        // The fit says that m is Normal(0, 2). Then y = 1.5 is observed, with a standard deviation of 1.
        var model = new Model(Fit(static random => 2 * random.NextNormal()));
        var m = model.Deterministic("m", model.Fitted("m"));
        model.Normal("y", m, 1, observed: 1.5);
        var updated = model.Update(seed: 1);

        var precision = (1 / 4.0) + 1;
        Assert.True(updated.IsWeighted);
        AssertUpdated(updated["m"], 1.5 / precision, Math.Sqrt(1 / precision));
    }

    /// <summary>
    /// For the same fit and data, <see cref="ChainDiagnosticsTests"/> gives the closed form: the weighted mean is as
    /// precise as that of 0.8502 times as many independent draws. Ignoring the weights would give 1.
    /// </summary>
    [Fact]
    public void The_effective_sample_size_allows_for_the_weights()
    {
        var model = new Model(Fit(static random => 2 * random.NextNormal()));
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 1, observed: 1.5);
        var updated = model.Update(seed: 1);

        Assert.Equal(0.8502203974271352, updated["m"].Summary().EffectiveSampleSize / (4 * 2500), 0.085);
    }

    /// <summary>
    /// The fit's draws near 0.3 are about 0.0003 apart, so an observation this precise rules out all but one of them.
    /// The effective sample size is the warning that the update has failed, so it must be 1 and not missing.
    /// </summary>
    [Fact]
    public void The_effective_sample_size_is_one_when_one_draw_is_left()
    {
        var model = new Model(Fit(static random => random.NextNormal()));
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 1e-7, observed: 0.3);
        var updated = model.Update(seed: 1);

        Assert.Equal(1, updated.Weights().Count(static weight => weight > 0));
        Assert.Equal(1, updated["m"].Summary().EffectiveSampleSize);
        Assert.Equal(double.PositiveInfinity, updated.ParetoK);
        Assert.Contains("Fit again with all the data.", updated.ToString(), StringComparison.Ordinal);
    }

    /// <summary>
    /// The weights are likelihoods of a normal observation, so none can exceed the likelihood at its peak. Weights
    /// with an upper limit have a tail of negative shape.
    /// </summary>
    [Fact]
    public void Data_that_the_fit_expects_gives_reliable_weights()
    {
        var model = new Model(Fit(static random => 2 * random.NextNormal()));
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 1, observed: 1.5);
        var updated = model.Update(seed: 1);

        Assert.True(updated.ParetoK < 0, $"Pareto k is {updated.ParetoK}.");
        Assert.True(updated.HasReliableWeights);
        Assert.DoesNotContain("Fit again", updated.ToString(), StringComparison.Ordinal);
    }

    /// <summary>
    /// An observation of 2.5 with a standard deviation of 0.1 favours values that only about 1 draw in 160 of a
    /// standard normal fit reaches. ArviZ gives Pareto k from 6 to 8 for twenty such fits of 10,000 draws.
    /// </summary>
    [Fact]
    public void Data_far_out_in_the_tail_of_the_fit_gives_weights_that_cannot_be_trusted()
    {
        var model = new Model(Fit(static random => random.NextNormal()));
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 0.1, observed: 2.5);
        var updated = model.Update(seed: 1);

        Assert.True(updated.ParetoK > 0.7, $"Pareto k is {updated.ParetoK}.");
        Assert.False(updated.HasReliableWeights);

        // Without new parameters there is nothing to move, so the warning stands.
        Assert.Equal(0, updated.Moves);
        Assert.Contains(
            "Pareto k should be no more than 0.70. A few draws carry too much of the weight for these estimates to be "
                + "reliable. Fit again with all the data.",
            updated.ToString(),
            StringComparison.Ordinal);
    }

    [Fact]
    public void Only_the_largest_weights_of_an_update_are_smoothed()
    {
        var model = new Model(Fit(static random => random.NextNormal()));
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 0.5, observed: 1);
        var updated = model.Update(seed: 1);
        var raw = RawWeights(updated);
        var smoothed = updated.Weights();

        // Normalising scales every weight in the same way. Smoothing changes some of the largest as well.
        var lowest = Array.IndexOf(raw, raw.Min());
        var scale = smoothed[lowest] / raw[lowest];
        var isChanged = raw.Select((weight, i) => Math.Abs((smoothed[i] / weight / scale) - 1) > 1e-9).ToArray();
        var lowestChanged = raw.Where((_, i) => isChanged[i]).Min();

        // No smoothed weight can exceed the largest, so the largest itself may be unchanged.
        Assert.InRange(isChanged.Count(static changed => changed), 1, raw.Length / 5);
        Assert.All(
            raw.Where((_, i) => !isChanged[i]),
            weight => Assert.True(weight < lowestChanged || weight == raw.Max()));
        Assert.Equal(1, smoothed.Sum(), 1e-14);
    }

    [Fact]
    public void Draws_without_weights_have_no_Pareto_k()
    {
        var fit = Fit(static random => random.NextNormal());
        var model = new Model(fit);
        model.Normal("level", model.Fitted("m"), 1);

        Assert.Equal(double.NaN, fit.ParetoK);
        Assert.Equal(double.NaN, model.Update(seed: 1).ParetoK);
    }

    [Fact]
    public void Weights_from_an_earlier_update_are_kept_when_nothing_new_is_observed()
    {
        var first = new Model(Fit(static random => 2 * random.NextNormal()));
        first.Normal("y", first.Deterministic("m", first.Fitted("m")), 1, observed: 1.5);
        var weighted = first.Update(seed: 1);

        var second = new Model(weighted);
        second.Deterministic("twice m", 2 * second.Fitted("m"));
        var again = second.Update(seed: 2);

        Assert.True(again.IsWeighted);
        Assert.Equal(weighted.Weights(), again.Weights());
        AssertUpdated(again["twice m"], 2 * 1.2, 2 * Math.Sqrt(0.8));
    }

    [Fact]
    public void A_new_parameter_with_data_gives_the_exact_posterior()
    {
        // The fit says that m is Normal(0, 1). A new member has a level of Normal(m, 1), and y = 1.5 is that level
        // with a standard deviation of 1.
        var model = new Model(Fit(static random => random.NextNormal()));
        var m = model.Deterministic("m", model.Fitted("m"));
        var level = model.Normal("level", m, 1);
        model.Normal("y", level, 1, observed: 1.5);
        var updated = model.Update(drawsEach: 10, seed: 1);

        // Before the data the level is Normal(0, sqrt 2), so its precision goes from 1/2 to 3/2.
        AssertUpdated(updated["level"], 1.5 / 1.5, Math.Sqrt(1 / 1.5));

        // The data also says something about m: y is Normal(m, sqrt 2), so the precision of m goes from 1 to 3/2.
        AssertUpdated(updated["m"], 0.75 / 1.5, Math.Sqrt(1 / 1.5));
    }

    [Fact]
    public void A_new_probability_has_the_exact_beta_posterior()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 1000));
        var probability = model.Beta("probability", 2, 3);
        model.Binomial("successes", 20, probability, observed: 14);
        var updated = model.Update(drawsEach: 10, seed: 1)["probability"];

        // The posterior is Beta(2 + 14, 3 + 6). SciPy gives its quantiles, and its density at each.
        AssertUpdated(updated, 16.0 / 25, Math.Sqrt(16.0 * 9 / (25 * 25 * 26)));
        AssertQuantile(updated.Summary(), 0.05, 0.4785771051929929, density: 1.0173844208923275);
        AssertQuantile(updated.Summary(), 0.95, 0.7884344428029714, density: 1.3357620096891043);
    }

    /// <summary>The strongest check: the update and a fit with all nine groups should describe the same posterior.</summary>
    [Fact]
    public void Updating_for_a_new_group_matches_fitting_again()
    {
        int[] trials = [12, 45, 8, 110, 30, 22, 64, 5];
        int[] successes = [3, 21, 1, 62, 9, 14, 25, 4];
        var fit = Groups(trials, successes).Sample(targetAccept: 0.95, seed: 1);

        var ninth = new Model(fit);
        var average = ninth.Deterministic("average", ninth.Fitted("average"));
        var spread = ninth.Deterministic("spread", ninth.Fitted("spread"));
        var rate = ninth.Deterministic("rate", Sigmoid(average + (spread * ninth.Normal("deviation", 0, 1))));
        ninth.Binomial("successes", 20, rate, observed: 3);
        var updated = ninth.Update(drawsEach: 10, seed: 1);

        var refit = Groups([.. trials, 20], [.. successes, 3]).Sample(targetAccept: 0.95, seed: 2);

        AssertSame(refit["rate"].Summary(8), updated["rate"].Summary());
        AssertSame(refit["average"].Summary(), updated["average"].Summary());
        AssertSame(refit["spread"].Summary(), updated["spread"].Summary());
    }

    [Fact]
    public void Updating_twice_is_the_same_as_updating_once_with_all_the_data()
    {
        var fit = Fit(static random => 2 * random.NextNormal());
        var once = Observe(fit, [1.5, 0.3]);
        var twice = Observe(Observe(fit, [1.5]), [0.3]);

        Assert.Equal(once["m"].Draws(), twice["m"].Draws());
        Assert.All(once.Weights().Zip(twice.Weights()), static pair => Assert.Equal(1, pair.Second / pair.First, 1e-12));

        static Posterior Observe(Posterior from, double[] y)
        {
            var model = new Model(from);
            model.Normal("y", model.Deterministic("m", model.Fitted("m")), 1, observed: y);
            return model.Update(seed: 1);
        }
    }

    /// <summary>The weights before smoothing, which a later update multiplies.</summary>
    [Fact]
    public void Each_repeat_gets_the_weight_of_its_fitted_draw_times_its_own_likelihood()
    {
        var first = new Model(Fit(static random => random.NextNormal(), chains: 2, draws: 5));
        first.Normal("y", first.Deterministic("m", first.Fitted("m")), 1, observed: 1);
        var weighted = first.Update(seed: 1);
        var previous = RawWeights(weighted);

        var next = new Model(weighted);
        var level = next.Normal("level", next.Fitted("m"), 1);
        next.Normal("y", level, 1, observed: 0);
        var updated = next.Update(drawsEach: 3, seed: 1);
        var expected = updated["level"].Draws().Select((x, i) => previous[i / 3] * Math.Exp(-0.5 * x * x)).ToArray();
        var total = expected.Sum();

        Assert.All(RawWeights(updated), (weight, i) => Assert.Equal(expected[i] / total, weight, 1e-15));
    }

    [Fact]
    public void A_constant_likelihood_cannot_erase_the_information_from_another_update()
    {
        // The constant log likelihood is about -5e29. Adding a log weight of order one to it loses that weight.
        var fit = Fit(static random => random.NextNormal(), draws: 50);
        var expected = Observe(fit, informative: true);
        var constantFirst = Observe(Observe(fit, informative: false), informative: true);
        var constantLast = Observe(expected, informative: false);

        Assert.Equal(expected.Weights(), constantFirst.Weights());
        Assert.Equal(expected.Weights(), constantLast.Weights());

        static Posterior Observe(Posterior from, bool informative)
        {
            var model = new Model(from);
            var m = model.Deterministic("m", model.Fitted("m"));
            model.Normal("y", informative ? m : 0, 1, observed: informative ? 0.5 : 1e15);
            return model.Update(seed: 1);
        }
    }

    [Fact]
    public void Without_data_a_new_parameter_follows_its_prior()
    {
        var model = new Model(Fit(static random => random.NextNormal()));
        model.Normal("level", model.Fitted("m"), 0.5);
        var updated = model.Update(drawsEach: 4, seed: 1);

        Assert.False(updated.IsWeighted);
        Assert.Equal(4 * 2500, updated.Draws);
        SamplingTests.AssertPosterior(updated["level"], 0, Math.Sqrt(1.25));

        // Four levels share each m, so they are not independent. The mean of all the levels has a variance of
        // (1 + 0.25 / 4) / 10,000, which is what 10,000 × 1.25 / 1.0625 independent levels would give.
        Assert.Equal(1, updated["level"].Summary().EffectiveSampleSize / (10_000 * 1.25 / 1.0625), 0.15);
    }

    [Fact]
    public void A_prior_can_depend_on_an_earlier_new_parameter()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 1000));
        var first = model.Normal("first", 0, 1, new Dimension("group", 3));
        var second = model.Normal("second", first, 0.1);
        model.Deterministic("difference", second - first);
        var updated = model.Update(drawsEach: 2, seed: 1);

        for (var element = 0; element < 3; element++)
        {
            SamplingTests.AssertPosterior(updated["second"], 0, Math.Sqrt(1.01), element);
            SamplingTests.AssertPosterior(updated["difference"], 0, 0.1, element);
        }
    }

    [Fact]
    public void Each_draw_of_the_fit_is_used_with_several_values_of_a_new_parameter()
    {
        var fit = Fit(static random => random.NextNormal(), chains: 2, draws: 5);
        var model = new Model(fit);
        model.Deterministic("m", model.Fitted("m"));
        model.Normal("level", 0, 1);
        var updated = model.Update(drawsEach: 3, seed: 1);

        Assert.Equal(2, updated.Chains);
        Assert.Equal(15, updated.Draws);
        Assert.Equal(fit["m"].Draws().SelectMany(static m => new[] { m, m, m }), updated["m"].Draws());
        Assert.Equal(30, updated["level"].Draws().Distinct().Count());
        Assert.Equal(30, updated.Weights().Length);
    }

    [Fact]
    public void Without_new_parameters_each_draw_of_the_fit_is_used_once()
    {
        var fit = Fit(static random => random.NextNormal(), chains: 2, draws: 5);
        var model = new Model(fit);
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 1, observed: 0.5);
        var updated = model.Update(drawsEach: 10, seed: 1);

        Assert.Equal(5, updated.Draws);
        Assert.Equal(fit["m"].Draws(), updated["m"].Draws());
    }

    [Fact]
    public void The_weights_are_the_probabilities_of_the_data()
    {
        var fit = Fit(static random => random.NextNormal(), chains: 2, draws: 5);
        var model = new Model(fit);
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 1, observed: 0.5);
        var weights = model.Update(seed: 1).Weights();

        double[] expected = [.. fit["m"].Draws().Select(static m => Math.Exp(-0.5 * (0.5 - m) * (0.5 - m)))];
        Assert.Equal(1, weights.Sum(), 1e-15);
        Assert.All(weights.Zip(expected), pair => Assert.Equal(pair.Second / expected.Sum(), pair.First, 1e-15));
    }

    [Fact]
    public void A_seed_repeats_the_update_and_another_seed_does_not()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Normal("level", model.Fitted("m"), 1);

        var first = model.Update(seed: 8)["level"].Draws();

        Assert.Equal(first, model.Update(seed: 8)["level"].Draws());
        Assert.NotEqual(first, model.Update(seed: 9)["level"].Draws());
    }

    /// <summary>
    /// The fit here takes its values from the start of each chain's random numbers for seed 1, as a sampler does. A
    /// new parameter drawn from the same numbers would repeat the fit's values, and would not be independent of them.
    /// </summary>
    [Fact]
    public void An_update_does_not_reuse_the_random_numbers_of_the_fit()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Deterministic("m", model.Fitted("m"));
        model.Normal("level", 0, 1);
        var updated = model.Update(drawsEach: 1, seed: 1);

        Assert.Empty(updated["level"].Draws().Intersect(updated["m"].Draws()));
    }

    [Fact]
    public void Updates_in_a_row_do_not_reuse_each_others_random_numbers()
    {
        var first = new Model(Fit(static random => random.NextNormal(), draws: 50));
        first.Normal("a", 0, 1);

        var second = new Model(first.Update(drawsEach: 1, seed: 1));
        second.Deterministic("a", second.Fitted("a"));
        second.Normal("b", 0, 1);
        var updated = second.Update(drawsEach: 1, seed: 1);

        Assert.Empty(updated["b"].Draws().Intersect(updated["a"].Draws()));
    }

    /// <summary>
    /// An earlier update gave some draws no weight. Whatever a later model makes of them, they still count for
    /// nothing, so values that give it no valid parameters are not an error.
    /// </summary>
    [Fact]
    public void A_draw_that_an_earlier_update_ruled_out_stays_out_whatever_its_values()
    {
        // A fifth of the fitted probabilities are exactly 1, which 3 successes in 10 trials rule out.
        var fit = Fit(
            static random =>
            {
                var probability = random.NextDouble();
                return probability < 0.8 ? probability : 1;
            },
            draws: 50);

        var first = new Model(fit);
        first.Binomial("successes", 10, first.Deterministic("m", first.Fitted("m")), observed: 3);
        var weighted = first.Update(seed: 1);
        var before = weighted.Weights();
        Assert.Contains(0, before);

        // At those draws this standard deviation is 0, so the probability of y is not a number.
        var data = new Model(weighted);
        data.Normal("y", 0, 1 - data.Deterministic("m", data.Fitted("m")), observed: 0.2);
        var after = data.Update(seed: 1).Weights();

        Assert.All(before.Zip(after), static pair => Assert.Equal(pair.First == 0, pair.Second == 0));

        // Here the prior of the new parameter has that standard deviation, so its draw is not a number either.
        var parameter = new Model(weighted);
        var spread = 1 - parameter.Fitted("m");
        parameter.Normal("y", parameter.Normal("level", 0, spread), spread, observed: 0.2);
        var updated = parameter.Update(drawsEach: 2, seed: 1);
        after = updated.Weights();

        Assert.All(Enumerable.Range(0, after.Length), i => Assert.Equal(before[i / 2] == 0, after[i] == 0));
        Assert.True(double.IsFinite(updated["level"].Summary().Mean));
    }

    /// <summary>
    /// The value that a fit estimated is <c>Fitted("mean")</c>, not the expression that the fitted model used for its
    /// parameter. That expression would silently take the value of whatever has the same place in the new model.
    /// </summary>
    [Fact]
    public void An_expression_of_another_model_is_rejected()
    {
        var model = new Model();
        var mean = model.Normal("mean", 0, 1);
        var fit = model.Sample(draws: 20, tune: 20, chains: 2, seed: 1);

        var inAPrior = new Model(fit);
        inAPrior.Normal("level", mean, 1);

        var inData = new Model(fit);
        var fitted = inData.Deterministic("m", inData.Fitted("mean"));
        inData.Normal("y", mean, 1, observed: 0.5);

        var recorded = new Model(fit);
        recorded.Deterministic("twice", 2 * mean);

        var fromAnotherUpdate = new Model(fit);
        fromAnotherUpdate.Deterministic("m", fitted);

        Assert.All(
            new[] { inAPrior, inData, recorded, fromAnotherUpdate },
            static wrong => Assert.Contains(
                "another model",
                Assert.Throws<InvalidOperationException>(() => wrong.Update()).Message,
                StringComparison.Ordinal));

        var fittedAgain = new Model();
        fittedAgain.Normal("x", mean, 1);
        Assert.Throws<InvalidOperationException>(() => fittedAgain.Sample());
        Assert.Throws<InvalidOperationException>(() => fittedAgain.Compile());

        var withAFittedValue = new Model();
        withAFittedValue.Normal("x", fitted, 1);
        Assert.Throws<InvalidOperationException>(() => withAFittedValue.Sample());

        // A model's own parameters and fitted values are still accepted.
        Assert.Equal(40, model.Sample(draws: 20, tune: 20, chains: 2, seed: 1).Weights().Length);
    }

    [Fact]
    public void A_fitted_curve_can_be_used_at_any_input()
    {
        var approximation = new Hsgp(centre: 5, halfWidth: 10, waves: 6);
        var model = new Model();
        var amplitude = model.HalfNormal("amplitude", 1);
        var curve = model.GaussianProcess("curve", approximation, lengthScale: 2, amplitude);
        model.Normal("y", curve.At(1, 3, 5, 7, 9), 0.5, observed: new double[] { 0.2, 0.9, 1.1, 0.4, -0.3 });
        model.Deterministic("at 4", curve.At(4));
        var fit = model.Sample(draws: 50, tune: 100, chains: 2, seed: 1);

        var later = new Model(fit);
        var fitted = later.FittedGaussianProcess("curve", lengthScale: 2, later.Fitted("amplitude"));
        later.Deterministic("at 4", fitted.At(4));
        later.Deterministic("at 6", fitted.At(6));
        later.Deterministic("repeated", fitted.At(6, 4, 6));
        var updated = later.Update(seed: 1);

        Assert.All(
            fit["at 4"].Draws().Zip(updated["at 4"].Draws()),
            static pair => Assert.Equal(pair.First, pair.Second, 1e-12));
        Assert.NotEqual(updated["at 4"].Draws(), updated["at 6"].Draws());
        Assert.Equal(updated["at 6"].Draws(), updated["repeated"].Draws(0));
        Assert.Equal(updated["at 4"].Draws(), updated["repeated"].Draws(1));
        Assert.Equal(updated["at 6"].Draws(), updated["repeated"].Draws(2));

        Assert.Throws<KeyNotFoundException>(() => later.FittedGaussianProcess("another", 2, later.Fitted("amplitude")));
        Assert.Throws<InvalidOperationException>(() => new Model().FittedGaussianProcess("curve", 2, 1));
    }

    /// <summary>
    /// The weights of a curve's waves describe the curve only together with the interval that the waves span. The same
    /// weights over an interval with another middle give a different curve, and nothing in the weights shows it. The
    /// draws therefore keep the interval, and no later program has to state it again.
    /// </summary>
    [Fact]
    public void A_fitted_curve_keeps_its_interval_through_a_file_and_through_updates()
    {
        // Not centred on zero, and wider on one side of the data than the other.
        var model = new Model();
        var amplitude = model.HalfNormal("amplitude", 1);
        var curve = model.GaussianProcess(
            "curve", new Hsgp(centre: 42, halfWidth: 96, waves: 7), lengthScale: 20, amplitude);
        double[] heights = [0.2, 0.9, 1.1, 0.4];
        model.Normal("y", curve.At(24, 36, 48, 60), 0.5, observed: heights);
        model.Deterministic("at 30", curve.At(30));
        var fit = model.Sample(draws: 30, tune: 100, chains: 2, seed: 1);
        var expected = fit["at 30"].Draws();

        using var file = new MemoryStream();
        fit.Keep("amplitude", "curve weights").Save(file);
        file.Position = 0;
        var loaded = Posterior.Load(file);

        var first = new Model(loaded);
        first.Deterministic("amplitude", first.Fitted("amplitude"));
        first.Deterministic("curve weights", first.Fitted("curve weights"));
        first.Deterministic("doubled weights", 2 * first.Fitted("curve weights"));
        first.Deterministic("at 30", Curve(first).At(30));
        var updated = first.Update(seed: 1);

        var second = new Model(updated);
        second.Deterministic("at 30", Curve(second).At(30));
        var updatedAgain = second.Update(seed: 1);

        Assert.All(expected.Zip(updated["at 30"].Draws()), static pair => Assert.Equal(pair.First, pair.Second, 1e-12));
        Assert.All(
            expected.Zip(updatedAgain["at 30"].Draws()),
            static pair => Assert.Equal(pair.First, pair.Second, 1e-12));

        // Only the weights as they were fitted still weigh the curve's waves.
        Assert.Throws<ArgumentException>(() => second.FittedGaussianProcess("doubled", 20, second.Fitted("amplitude")));

        static GaussianProcess Curve(Model from) =>
            from.FittedGaussianProcess("curve", lengthScale: 20, from.Fitted("amplitude"));
    }

    [Fact]
    public void Only_the_weights_of_a_curve_can_be_used_as_a_fitted_curve()
    {
        var model = new Model();
        model.Normal("odd weights", 0, 1, new Dimension("wave", 3));
        var later = new Model(model.Sample(draws: 20, tune: 20, chains: 2, seed: 1));

        var exception = Assert.Throws<ArgumentException>(() => later.FittedGaussianProcess("odd", 2, 1));
        Assert.Contains("'odd weights'", exception.Message, StringComparison.Ordinal);
    }

    /// <summary>An update can add a curve of its own, such as one child's departure from the population's curve.</summary>
    [Fact]
    public void A_curve_that_an_update_adds_can_be_used_by_the_next_update()
    {
        var first = new Model(Fit(static random => 0.5 + random.NextDouble(), draws: 50));
        var amplitude = first.Deterministic("m", first.Fitted("m"));
        var curve = first.GaussianProcess(
            "own", new Hsgp(centre: 3, halfWidth: 8, waves: 5), lengthScale: 2, amplitude);
        first.Deterministic("at 1", curve.At(1));
        var updated = first.Update(drawsEach: 2, seed: 1);

        var second = new Model(updated);
        second.Deterministic("at 1", second.FittedGaussianProcess("own", 2, second.Fitted("m")).At(1));
        var updatedAgain = second.Update(seed: 1);

        Assert.All(
            updated["at 1"].Draws().Zip(updatedAgain["at 1"].Draws()),
            static pair => Assert.Equal(pair.First, pair.Second, 1e-12));
    }

    [Fact]
    public void The_table_says_that_the_draws_are_weighted()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Normal("y", model.Deterministic("m", model.Fitted("m")), 1, observed: 0.5);
        var updated = model.Update(seed: 1);
        var table = updated.ToString();

        Assert.Contains(
            string.Create(
                CultureInfo.InvariantCulture,
                $"4 chains of 50 weighted draws, Pareto k {updated.ParetoK:F2}, 0 divergences in the fit, seed 1"),
            table,
            StringComparison.Ordinal);
        Assert.DoesNotContain("r-hat", table, StringComparison.Ordinal);
        Assert.Equal(double.NaN, model.Update(seed: 1)["m"].Summary().RHat);
    }

    [Fact]
    public void A_model_is_either_fitted_or_updated()
    {
        var fit = Fit(static random => random.NextNormal(), draws: 50);
        var fromFit = new Model(fit);
        fromFit.Normal("level", fromFit.Fitted("m"), 1);

        var alone = new Model();
        alone.Normal("x", 0, 1);

        Assert.Throws<InvalidOperationException>(() => fromFit.Sample());
        Assert.Throws<InvalidOperationException>(() => fromFit.Compile());
        Assert.Throws<InvalidOperationException>(() => alone.Update());
        Assert.Throws<InvalidOperationException>(() => alone.Fitted("x"));
        Assert.Throws<ArgumentNullException>(() => new Model(null!));
    }

    [Fact]
    public void A_name_the_fit_does_not_have_is_rejected()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));

        Assert.Contains(
            "'n'", Assert.Throws<KeyNotFoundException>(() => model.Fitted("n")).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_fitted_value_is_one_expression_however_often_it_is_asked_for()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));

        Assert.Same(model.Fitted("m"), model.Fitted("m"));
    }

    [Fact]
    public void An_update_must_record_something()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Normal("y", model.Fitted("m"), 1, observed: 0.5);

        Assert.Throws<InvalidOperationException>(() => model.Update());
    }

    [Fact]
    public void At_least_one_value_of_each_new_parameter_is_drawn()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Normal("level", 0, 1);

        Assert.Throws<ArgumentOutOfRangeException>(() => model.Update(drawsEach: 0));
    }

    [Fact]
    public void A_new_parameter_needs_a_distribution_that_can_be_drawn_from()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));

        Assert.Throws<NotSupportedException>(() => model.Parameter("count", new Binomial(10, 0.5)));

        // The rejected parameter left nothing behind, so its name is still free.
        model.Normal("count", 0, 1);
        Assert.Equal(["count"], model.Update(seed: 1).Variables.Select(static variable => variable.Name));
    }

    [Fact]
    public void Data_that_no_draw_allows_is_reported()
    {
        // Every fitted probability is 1, so 3 successes in 10 trials cannot happen.
        var model = new Model(Fit(static _ => 1.0, draws: 50));
        model.Binomial("successes", 10, model.Deterministic("m", model.Fitted("m")), observed: 3);

        Assert.Contains(
            "impossible", Assert.Throws<InvalidOperationException>(() => model.Update()).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_prior_with_parameters_it_does_not_allow_is_reported()
    {
        // About half the fitted values are negative, and a standard deviation cannot be.
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Normal("level", 0, model.Fitted("m"));

        Assert.Contains(
            "'level'", Assert.Throws<InvalidOperationException>(() => model.Update()).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Data_whose_probability_is_not_a_number_is_reported()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Normal("y", 0, model.Deterministic("m", model.Fitted("m")), observed: 0.5);

        Assert.Contains(
            "not a number", Assert.Throws<InvalidOperationException>(() => model.Update()).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Cancelling_stops_an_update()
    {
        var model = new Model(Fit(static random => random.NextNormal(), draws: 50));
        model.Normal("level", model.Fitted("m"), 1);

        Assert.ThrowsAny<OperationCanceledException>(
            () => model.Update(cancellationToken: new CancellationToken(canceled: true)));
        Assert.ThrowsAny<OperationCanceledException>(
            () => model.Update(drawsEach: int.MaxValue, cancellationToken: new CancellationToken(canceled: true)));
    }

    /// <summary>The weights before smoothing, normalised to add up to 1.</summary>
    internal static double[] RawWeights(Posterior posterior)
    {
        double[] logWeights = [.. posterior.LogWeights!.SelectMany(static chain => chain)];
        var highest = logWeights.Max();
        double[] weights = [.. logWeights.Select(logWeight => Math.Exp(logWeight - highest))];
        var total = weights.Sum();
        return [.. weights.Select(weight => weight / total)];
    }

    /// <summary>A fit of one scalar, "m", whose draws are exact and independent.</summary>
    internal static Posterior Fit(Func<RandomSource, double> draw, int chains = 4, int draws = 2500)
    {
        var values = new double[chains][];

        for (var chain = 0; chain < chains; chain++)
        {
            var random = new RandomSource(seed: 1, stream: (ulong)chain);
            values[chain] = [.. Enumerable.Range(0, draws).Select(_ => draw(random))];
        }

        return new Posterior(
            [new VariableDraws("m", 1, values)],
            [.. Enumerable.Range(0, chains).Select(static _ => Array.Empty<DrawStatistics>())],
            logWeights: null,
            seed: 1,
            updates: 0);
    }

    /// <summary>The model in the quick start: a rate for each group, and how far the groups differ.</summary>
    internal static Model Groups(int[] trials, int[] successes)
    {
        var model = new Model();
        var average = model.Normal("average", 0, 1.5);
        var spread = model.HalfNormal("spread", 1);
        var deviation = model.Normal("deviation", 0, 1, new Dimension("group", trials.Length));
        var rate = model.Deterministic("rate", Sigmoid(average + (spread * deviation)));
        model.Binomial("successes", trials, rate, observed: successes);
        return model;
    }

    internal static void AssertUpdated(PosteriorVariable variable, double mean, double sd)
    {
        var summary = variable.Summary();
        var standardError = sd / Math.Sqrt(summary.EffectiveSampleSize);

        Assert.True(summary.EffectiveSampleSize > 400, $"The effective sample size is {summary.EffectiveSampleSize}.");
        Assert.Equal(mean, summary.Mean, Tolerance * standardError);

        // A standard deviation is known about as precisely as a mean from half as many draws.
        Assert.Equal(sd, summary.StandardDeviation, Tolerance * standardError);
    }

    /// <summary>The standard error of a quantile is sqrt(p (1 - p) / n), divided by the density there.</summary>
    internal static void AssertQuantile(ElementSummary summary, double probability, double expected, double density)
    {
        var actual = probability < 0.5 ? summary.Lower : summary.Upper;
        var standardError = Math.Sqrt(probability * (1 - probability) / summary.EffectiveSampleSize) / density;

        Assert.Equal(expected, actual, Tolerance * standardError);
    }

    internal static void AssertSame(ElementSummary refit, ElementSummary updated)
    {
        var standardError = Math.Sqrt(
            (refit.StandardDeviation * refit.StandardDeviation / refit.EffectiveSampleSize)
            + (updated.StandardDeviation * updated.StandardDeviation / updated.EffectiveSampleSize));

        Assert.True(refit.EffectiveSampleSize > 400, $"The refit's effective sample size is {refit.EffectiveSampleSize}.");
        Assert.True(updated.EffectiveSampleSize > 400, $"The update's effective sample size is {updated.EffectiveSampleSize}.");
        Assert.Equal(refit.Mean, updated.Mean, Tolerance * standardError);
        Assert.Equal(refit.StandardDeviation, updated.StandardDeviation, 0.1 * refit.StandardDeviation);
    }
}
