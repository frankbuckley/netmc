namespace NetMC.Tests;

/// <summary>Analytic answers and frozen format-1 files for comparing inference engines.</summary>
public class MigrationTests
{
    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 2)]
    [InlineData(2.25, 1)]
    [InlineData(-1, 0.5)]
    public void Gaussian_design_has_the_exact_joint_density_and_gradient(double a, double b)
    {
        var model = new Model();
        var beta = model.Normal("beta", 0, 1, new Dimension("coefficient", 2));
        var design = new Matrix(new double[,] { { 1, -1 }, { 1, 0 }, { 1, 1 } });
        model.Normal("y", Functions.Dot(design, beta), 1, observed: new double[] { 1, 4, 4 });

        var gradient = new double[2];
        var logJoint = model.Compile().Evaluate([a, b], gradient);

        // Expand the three squared residuals and the two independent standard normal priors.
        var quadratic = 33 - (18 * a) - (6 * b) + (4 * a * a) + (3 * b * b);
        Assert.Equal((-2.5 * Math.Log(2 * Math.PI)) - (quadratic / 2), logJoint, 12);
        Assert.Equal(9 - (4 * a), gradient[0], 12);
        Assert.Equal(3 - (3 * b), gradient[1], 12);
    }

    [Fact]
    public void Two_batches_recover_the_beta_posterior_and_survive_a_restart()
    {
        var prior = new Model();
        prior.Beta("p", 2, 2);
        var original = prior.Sample(draws: 1000, tune: 1000, chains: 4, seed: 1);

        // Three successes in ten give Beta(5,9). Seven more in ten give Beta(12,12).
        var first = Observe(original, 3);
        var second = Observe(first, 7);
        Assert.InRange(Math.Abs(first["p"].Summary().Mean - (5.0 / 14)), 0, 0.02);
        Assert.InRange(Math.Abs(second["p"].Summary().Mean - 0.5), 0, 0.02);
        Assert.InRange(Math.Abs(second["p"].Summary().StandardDeviation - 0.1), 0, 0.01);

        using var stream = new MemoryStream();
        first.Keep("p").Save(stream);
        stream.Position = 0;
        var restarted = Observe(Posterior.Load(stream), 7);
        Assert.Equal(2, restarted.Updates);
        Assert.Equal(second["p"].Draws(), restarted["p"].Draws());
        Assert.Equal(second.Weights(), restarted.Weights());
        CheckRatios(restarted, 10, 10);
    }

    [Fact]
    public void The_saved_update_number_selects_the_next_random_stream()
    {
        var first = DrawLevel(Read("original"));
        var second = DrawLevel(Read("weighted"));
        var trimmed = DrawLevel(Read("trimmed"));

        // All three files have identical p draws. Only the update number changes the innovations.
        Assert.NotEqual(first["level"].Draws(), second["level"].Draws());
        Assert.Equal(second["level"].Draws(), trimmed["level"].Draws());
        Assert.Equal(second.Weights(), trimmed.Weights());
        Assert.Equal(2, trimmed.Updates);

        static Posterior DrawLevel(Posterior prior)
        {
            var model = new Model(prior);
            model.Normal("level", model.Fitted("p"), 1);
            return model.Update(drawsEach: 1, seed: 1, moves: 0);
        }
    }

    [Fact]
    public void Frozen_files_retain_the_original_fit_and_continue_from_raw_weights()
    {
        var original = Read("original");
        var weighted = Read("weighted");
        var trimmed = Read("trimmed");
        var shortRun = Read("moved");
        var moved = Read("moved-256");
        Assert.Equal(0, original.Updates);
        Assert.False(original.IsWeighted);
        Assert.Equal(0.8254381805567452, original["p"].Draws()[0]);
        Assert.Equal(original["p"].Draws(), weighted["p"].Draws());
        Assert.Equal(original["twice"].Draws(), weighted["twice"].Draws());
        Assert.Equal("p", Assert.Single(trimmed.Variables).Name);
        Assert.Equal(weighted["p"].Draws(), trimmed["p"].Draws());
        Assert.Equal(weighted.Weights(), trimmed.Weights());
        CheckRatios(weighted, 3, 7);
        CheckRatios(trimmed, 3, 7);

        foreach (var fit in new[] { weighted, trimmed, shortRun, moved })
        {
            Assert.Equal(1, fit.Updates);
            for (var chain = 0; chain < original.Chains; chain++)
            {
                Assert.Equal(original.Statistics(chain), fit.Statistics(chain));
            }
        }

        // The two chains start far apart. Ten moves leave the first chain well below the target.
        Assert.Equal(10, shortRun.Moves);
        Assert.False(shortRun.IsWeighted);
        Assert.True(shortRun["level"].Summary().RHat > 1.1);
        Assert.Equal(256, moved.Moves);
        Assert.False(moved.IsWeighted);
        Assert.All(moved["level"].Draws(), value => Assert.InRange(value, 2.49, 2.51));

        var continued = Observe(trimmed, 7);
        Assert.Equal(2, continued.Updates);
        Assert.Equal(Observe(weighted, 7).Weights(), continued.Weights());
        CheckRatios(continued, 10, 10);
    }

    private static Posterior Read(string name)
    {
        var fit = Posterior.Load(Path.Combine(AppContext.BaseDirectory, "Migration", name + ".json"));
        Assert.Equal(1UL, fit.Seed);
        Assert.Equal(2, fit.Chains);
        Assert.Equal(32, fit.Draws);
        return fit;
    }

    private static Posterior Observe(Posterior prior, int successes)
    {
        var model = new Model(prior);
        var p = model.Deterministic("p", model.Fitted("p"));
        model.Deterministic("twice", 2 * p);
        model.Binomial("hits", 10, p, observed: successes);
        return model.Update(drawsEach: 1, seed: 1, moves: 0);
    }

    // A common additive constant cancels from all log weight ratios, including across chains.
    private static void CheckRatios(Posterior fit, int successes, int failures)
    {
        double LogLikelihood(double p) => (successes * Math.Log(p)) + (failures * Math.Log(1 - p));

        var draws = fit["p"].Draws();
        Assert.NotNull(fit.LogWeights);
        var raw = fit.LogWeights.SelectMany(chain => chain).ToArray();
        Assert.Equal(draws.Length, raw.Length);
        for (var i = 1; i < draws.Length; i++)
        {
            var expected = LogLikelihood(draws[i]) - LogLikelihood(draws[0]);
            Assert.Equal(expected, raw[i] - raw[0], 10);
        }
    }
}
