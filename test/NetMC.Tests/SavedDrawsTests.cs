using System.Text;
using System.Text.Json.Nodes;

namespace NetMC.Tests;

/// <summary>Draws are saved by one program and loaded by another, so a file must give back exactly what was saved.</summary>
public class SavedDrawsTests
{
    [Fact]
    public void A_fit_is_the_same_after_saving_and_loading()
    {
        var fit = Fit();

        AssertSame(fit, Posterior.Load(new MemoryStream(Save(fit))));
    }

    [Fact]
    public void Weights_are_the_same_after_saving_and_loading()
    {
        // Large positive log odds round the probability to 1, which rules out a failure.
        var prior = new Model();
        prior.Deterministic("m", Functions.Sigmoid(100 * prior.Normal("x", 0, 1)));
        var probabilities = prior.Sample(draws: 50, tune: 40, chains: 2, seed: 4);
        var model = new Model(probabilities);
        model.Binomial("successes", 1, model.Deterministic("m", model.Fitted("m")), observed: 0);
        var updated = model.Update(seed: 3);

        Assert.Contains(0, updated.Weights());
        Assert.Contains("\"-Infinity\"", Encoding.UTF8.GetString(Save(updated)), StringComparison.Ordinal);
        AssertSame(updated, Posterior.Load(new MemoryStream(Save(updated))));
    }

    [Fact]
    public void An_update_from_loaded_draws_is_the_same_as_one_from_the_fit()
    {
        var fit = Fit();
        var loaded = Posterior.Load(new MemoryStream(Save(fit)));

        AssertSame(Update(fit), Update(loaded));

        static Posterior Update(Posterior from)
        {
            var model = new Model(from);
            var level = model.Normal("level", model.Fitted("x")[1], 1);
            model.Normal("y", level, 0.5, observed: 0.2);
            return model.Update(seed: 5);
        }
    }

    /// <summary>
    /// An update takes random numbers that no earlier step took, so the draws must remember how many updates made
    /// them. Without that, the second update below would draw its new parameter from the numbers the first one used.
    /// </summary>
    [Fact]
    public void A_second_update_is_the_same_from_loaded_or_trimmed_draws()
    {
        var first = new Model(Fit());
        first.Deterministic("x", first.Fitted("x"));
        first.Normal("level", first.Fitted("total"), 1);
        var updated = first.Update(drawsEach: 1, seed: 5);
        var expected = Second(updated);

        Assert.Equal(1, updated.Updates);
        Assert.Equal(2, expected.Updates);
        AssertSame(expected, Second(Posterior.Load(new MemoryStream(Save(updated)))));
        AssertSame(expected, Second(updated.Keep("x")));

        static Posterior Second(Posterior from)
        {
            var model = new Model(from);
            model.Normal("other", model.Fitted("x")[0], 1);
            return model.Update(drawsEach: 1, seed: 5);
        }
    }

    /// <summary>
    /// 4 × 1,073,741,825 is 4 more than 2 to the power 32, so in 32-bit arithmetic it equals the 4 values that each
    /// chain of "total" holds.
    /// </summary>
    [Fact]
    public void A_length_that_only_fits_the_draws_by_overflowing_is_rejected()
    {
        var saved = Encoding.UTF8.GetString(Save(Fit(draws: 4)));
        const string Length = "\"name\":\"total\",\"length\":1,";
        Assert.Contains(Length, saved, StringComparison.Ordinal);
        var changed = saved.Replace(Length, "\"name\":\"total\",\"length\":1073741825,", StringComparison.Ordinal);

        Assert.Throws<InvalidDataException>(() => Posterior.Load(new MemoryStream(Encoding.UTF8.GetBytes(changed))));
    }

    /// <summary>
    /// The weights of a curve's waves mean nothing without the interval that the waves span, so a file holds both.
    /// </summary>
    [Fact]
    public void A_curve_has_the_same_interval_after_saving_and_loading()
    {
        var fit = FitCurve();
        var saved = Encoding.UTF8.GetString(Save(fit));
        var loaded = Posterior.Load(new MemoryStream(Save(fit)));

        Assert.Contains("\"interval\":{\"centre\":5,\"halfWidth\":12.5}", saved, StringComparison.Ordinal);
        Assert.Equal(new WaveInterval(5, 12.5), fit["curve weights"].Interval);
        Assert.Null(fit["amplitude"].Interval);
        AssertSame(fit, loaded);
        AssertSame(fit.Keep("curve weights"), loaded.Keep("curve weights"));
        Assert.Equal(fit["curve weights"].Interval, fit.Keep("curve weights")["curve weights"].Interval);
    }

    [Theory]
    [InlineData("\"centre\":5", "\"centre\":\"NaN\"")]
    [InlineData("\"centre\":5", "\"centre\":\"Infinity\"")]
    [InlineData("\"halfWidth\":12.5", "\"halfWidth\":0")]
    [InlineData("\"halfWidth\":12.5", "\"halfWidth\":-12.5")]
    [InlineData("\"halfWidth\":12.5", "\"halfWidth\":\"Infinity\"")]
    [InlineData("\"halfWidth\":12.5", "\"halfWidth\":\"NaN\"")]
    [InlineData("\"centre\":5,\"halfWidth\":12.5", "")]
    public void A_curve_whose_interval_cannot_hold_waves_is_rejected(string from, string to) =>
        AssertRejected(FitCurve(), from, to);

    /// <summary>A number that is missing would read as 0. A centre of 0 is a valid interval, but not the fit's.</summary>
    [Theory]
    [InlineData("\"centre\":5,", "")]
    [InlineData(",\"halfWidth\":12.5", "")]
    [InlineData("\"centre\":5", "\"center\":5")]
    [InlineData("\"centre\":5", "\"Centre\":5")]
    [InlineData("\"centre\":5", "\"centre\":null")]
    public void A_curve_whose_interval_lacks_a_number_is_rejected(string from, string to) =>
        AssertRejected(FitCurve(), from, to);

    [Fact]
    public void Keeping_some_variables_leaves_their_draws_and_everything_else_unchanged()
    {
        var fit = Fit();
        var kept = fit.Keep("total", "total");

        Assert.Equal(["total"], kept.Variables.Select(static variable => variable.Name));
        Assert.Equal(fit["total"].Draws(), kept["total"].Draws());
        Assert.Equal(fit.Seed, kept.Seed);
        Assert.Equal(fit.Divergences, kept.Divergences);
        Assert.Equal(fit.Statistics(1), kept.Statistics(1));
        Assert.True(Save(kept).Length < Save(fit).Length);
        Assert.Equal(["total", "x"], fit.Keep("total", "x").Variables.Select(static variable => variable.Name));

        Assert.Throws<KeyNotFoundException>(() => fit.Keep("total", "y"));
        Assert.Throws<ArgumentException>(() => fit.Keep());
    }

    [Fact]
    public void Keeping_some_variables_keeps_the_weights()
    {
        var model = new Model(Fit());
        model.Deterministic("x", model.Fitted("x"));
        model.Normal("y", model.Deterministic("total", model.Fitted("total")), 1, observed: 0.4);
        var updated = model.Update(seed: 2);

        Assert.Equal(updated.Weights(), updated.Keep("total").Weights());
        Assert.Equal(updated.ParetoK, updated.Keep("total").ParetoK);
        Assert.Equal(updated["total"].Summary(), updated.Keep("total")["total"].Summary());
    }

    [Fact]
    public void Draws_can_be_saved_to_a_file()
    {
        var fit = Fit();
        var path = Path.Combine(Path.GetTempPath(), $"netmc-test-{Guid.NewGuid():N}.json");

        try
        {
            fit.Save(path);
            AssertSame(fit, Posterior.Load(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("")]
    [InlineData("null")]
    [InlineData("{}")]
    [InlineData("[1, 2]")]
    [InlineData("not JSON")]
    [InlineData("""{"format":1}""")]
    [InlineData("""{"format":1,"seed":1,"variables":[],"statistics":[]}""")]
    [InlineData("""{"format":1,"seed":1,"variables":[null],"statistics":[null]}""")]
    [InlineData("""{"format":1,"seed":1,"variables":[{"name":"x","length":1,"chains":[null]}],"statistics":[null]}""")]
    public void Something_that_is_not_saved_draws_is_rejected(string content) =>
        Assert.Throws<InvalidDataException>(() => Posterior.Load(new MemoryStream(Encoding.UTF8.GetBytes(content))));

    /// <summary>Each change makes a file whose parts no longer fit together.</summary>
    [Theory]
    [InlineData("\"format\":1", "\"format\":2")]
    [InlineData("\"seed\":4,", "")]
    [InlineData("\"updates\":0,", "")]
    [InlineData("\"updates\":0", "\"updates\":0,\"updates\":1")]
    [InlineData("\"logWeights\":null", "\"logWeight\":null")]
    [InlineData("\"updates\":0", "\"updates\":-1")]
    [InlineData("\"length\":2", "\"length\":3")]
    [InlineData("\"length\":2", "\"length\":0")]
    [InlineData("\"name\":\"total\"", "\"name\":\"x\"")]
    [InlineData("\"name\":\"total\"", "\"name\":\"\"")]
    [InlineData("\"name\":\"total\"", "\"name\":\"  \"")]
    [InlineData("\"name\":\"total\"", "\"name\":\"total\\u001b[2J\"")]
    [InlineData("\"diverged\":[", "\"diverged\":[true,")]
    [InlineData("\"logWeights\":null", "\"logWeights\":[[1,2]]")]
    [InlineData("\"logWeights\":null", "\"logWeights\":[[0,0,0,0,0],[0,0,0,0,\"NaN\"]]")]
    [InlineData("\"logWeights\":null", "\"logWeights\":[[\"NaN\",0,0,0,0],[0,0,0,0,0]]")]
    [InlineData("\"logWeights\":null", "\"logWeights\":[[0,0,\"Infinity\",0,0],[0,0,0,0,0]]")]
    [InlineData("\"logWeights\":null", "\"logWeights\":[[0,0,0,0,0],[0,0,0,0,\"Infinity\"]]")]
    [InlineData("\"logWeights\":null", "\"logWeights\":[[\"-Infinity\",\"-Infinity\",\"-Infinity\",\"-Infinity\",\"-Infinity\"],[\"-Infinity\",\"-Infinity\",\"-Infinity\",\"-Infinity\",\"-Infinity\"]]")]
    [InlineData("\"statistics\":[", "\"statistics\":[null,")]
    [InlineData("\"treeDepth\":[", "\"other\":[")]
    [InlineData("\"moves\":0", "\"moves\":-1")]
    [InlineData("\"moves\":0", "\"moves\":3")]
    public void A_file_whose_parts_do_not_fit_is_rejected(string from, string to) =>
        AssertRejected(Fit(draws: 5), from, to);

    [Theory]
    [InlineData("logDensity", "\"NaN\"")]
    [InlineData("acceptanceProbability", "1.1")]
    [InlineData("stepSize", "0")]
    [InlineData("treeDepth", "-1")]
    [InlineData("leapfrogSteps", "0")]
    public void Invalid_sampler_statistics_are_rejected(string field, string value)
    {
        var file = JsonNode.Parse(Save(Fit()))!;
        file["statistics"]![0]![field]![0] = JsonNode.Parse(value);
        AssertRejected(file);
    }

    /// <summary>Files saved before updates could move draws have no count of moves.</summary>
    [Fact]
    public void A_file_without_moves_has_none()
    {
        var fit = Fit(draws: 5);
        var file = JsonNode.Parse(Save(fit))!;
        Assert.True(file.AsObject().Remove("moves"));

        var loaded = Posterior.Load(new MemoryStream(Encoding.UTF8.GetBytes(file.ToJsonString())));
        Assert.Equal(0, loaded.Moves);
        AssertSame(fit, loaded);
    }

    [Fact]
    public void Moved_draws_are_the_same_after_saving_and_loading()
    {
        var moved = Moved();
        Assert.Equal(10, moved.Moves);
        AssertSame(moved, Posterior.Load(new MemoryStream(Save(moved))));
    }

    /// <summary>Moved draws count the same, so a file that gives them weights is wrong.</summary>
    [Fact]
    public void Moved_draws_with_weights_are_rejected()
    {
        var moved = Moved();
        var file = JsonNode.Parse(Save(moved))!;
        var chain = $"[{string.Join(',', Enumerable.Repeat('0', moved.Draws))}]";
        file["logWeights"] = JsonNode.Parse($"[{string.Join(',', Enumerable.Repeat(chain, moved.Chains))}]");

        var exception = Assert.Throws<InvalidDataException>(
            () => Posterior.Load(new MemoryStream(Encoding.UTF8.GetBytes(file.ToJsonString()))));
        Assert.Contains("the number of moves is invalid", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Statistics_belong_to_the_original_draws_even_after_an_update()
    {
        var model = new Model(Fit(draws: 5));
        model.Normal("new", 0, 1);
        var updated = model.Update(drawsEach: 3, seed: 4);
        AssertSame(updated, Posterior.Load(new MemoryStream(Save(updated))));

        // The arrays still agree with one another, but four original draws cannot give fifteen.
        var file = JsonNode.Parse(Save(updated))!;
        foreach (var chain in file["statistics"]!.AsArray())
        {
            foreach (var field in chain!.AsObject())
            {
                field.Value!.AsArray().RemoveAt(0);
            }
        }

        AssertRejected(file);
    }

    private static void AssertRejected(JsonNode file) =>
        Assert.Throws<InvalidDataException>(() => Posterior.Load(new MemoryStream(Encoding.UTF8.GetBytes(file.ToJsonString()))));

    [Fact]
    public void The_message_says_which_format_a_file_has()
    {
        var content = """{"format":7}""";
        var exception = Assert.Throws<InvalidDataException>(
            () => Posterior.Load(new MemoryStream(Encoding.UTF8.GetBytes(content))));

        Assert.Contains("format 7", exception.Message, StringComparison.Ordinal);
    }

    private static Posterior Fit(int draws = 40)
    {
        var model = new Model();
        var x = model.Normal("x", 0, 1, new Dimension("group", 2));
        model.Deterministic("total", x[0] + x[1]);
        return model.Sample(draws, tune: 40, chains: 2, seed: 4);
    }

    /// <summary>An update with data so precise that it resamples and moves the draws.</summary>
    private static Posterior Moved()
    {
        var model = new Model(Fit(draws: 200));
        var level = model.Normal("level", model.Fitted("total"), 1);
        model.Normal("y", level, 0.001, observed: 2.5);
        return model.Update(seed: 4);
    }

    private static Posterior FitCurve()
    {
        var model = new Model();
        var amplitude = model.HalfNormal("amplitude", 1);
        var curve = model.GaussianProcess(
            "curve", new Hsgp(centre: 5, halfWidth: 12.5, waves: 4), lengthScale: 3, amplitude);
        model.Normal("y", curve.At(1, 5, 9), 0.5, observed: new double[] { 0.2, 1.1, -0.3 });
        return model.Sample(draws: 5, tune: 40, chains: 2, seed: 4);
    }

    /// <summary>Changes one place in the file that holds <paramref name="posterior"/>, and expects it not to load.</summary>
    private static void AssertRejected(Posterior posterior, string from, string to)
    {
        var saved = Encoding.UTF8.GetString(Save(posterior));
        Assert.Contains(from, saved, StringComparison.Ordinal);

        // Only the first occurrence, so that one chain or one variable differs from the rest.
        var index = saved.IndexOf(from, StringComparison.Ordinal);
        var changed = string.Concat(saved.AsSpan(0, index), to, saved.AsSpan(index + from.Length));

        Assert.Throws<InvalidDataException>(() => Posterior.Load(new MemoryStream(Encoding.UTF8.GetBytes(changed))));
    }

    private static byte[] Save(Posterior posterior)
    {
        using var stream = new MemoryStream();
        posterior.Save(stream);
        return stream.ToArray();
    }

    private static void AssertSame(Posterior expected, Posterior actual)
    {
        Assert.Equal(expected.Seed, actual.Seed);
        Assert.Equal(expected.Updates, actual.Updates);
        Assert.Equal(expected.Chains, actual.Chains);
        Assert.Equal(expected.Draws, actual.Draws);
        Assert.Equal(expected.IsWeighted, actual.IsWeighted);
        Assert.Equal(expected.Divergences, actual.Divergences);
        Assert.Equal(expected.Weights(), actual.Weights());
        Assert.Equal(expected.ParetoK, actual.ParetoK);
        Assert.Equal(expected.Moves, actual.Moves);
        Assert.Equal(expected.Variables.Select(static variable => variable.Name), actual.Variables.Select(static variable => variable.Name));

        foreach (var variable in expected.Variables)
        {
            Assert.Equal(variable.Length, actual[variable.Name].Length);
            Assert.Equal(variable.Interval, actual[variable.Name].Interval);

            for (var element = 0; element < variable.Length; element++)
            {
                Assert.Equal(variable.Draws(element), actual[variable.Name].Draws(element));
            }
        }

        for (var chain = 0; chain < expected.Chains; chain++)
        {
            Assert.Equal(expected.Statistics(chain), actual.Statistics(chain));
        }

        Assert.Equal(expected.ToString(), actual.ToString());
    }
}
