using static NetMC.Functions;

namespace NetMC.Tests;

/// <summary>Mistakes in a model should fail where they are made, with a message that says what is wrong.</summary>
public class ModelTests
{
    private readonly Model _model = new();

    [Fact]
    public void A_name_can_be_used_once()
    {
        _model.Normal("x", 0, 1);

        Assert.Throws<ArgumentException>(() => _model.HalfNormal("x", 1));
        Assert.Throws<ArgumentException>(() => _model.Deterministic("x", 1));
    }

    [Fact]
    public void Variable_names_cannot_insert_rows_or_terminal_commands_into_the_summary()
    {
        Assert.Throws<ArgumentException>("name", () => _model.Normal("x\nextra", 0, 1));
        Assert.Throws<ArgumentException>("name", () => _model.Deterministic("x\u001b[2J", 1));
    }

    [Fact]
    public void A_parameter_takes_its_length_from_its_prior_or_its_dimension()
    {
        Assert.Equal(1, _model.Normal("scalar", 0, 1).Length);
        Assert.Equal(3, _model.Normal("from the prior", new double[] { 1, 2, 3 }, 1).Length);
        Assert.Equal(4, _model.Normal("from the dimension", 0, 1, new Dimension("group", 4)).Length);
        Assert.Throws<ArgumentException>(
            () => _model.Normal("both", new double[] { 1, 2, 3 }, 1, new Dimension("group", 4)));
    }

    [Fact]
    public void A_parameter_must_fit_in_the_remaining_position_vector()
    {
        _model.Normal("x", 0, 1);

        Assert.Throws<ArgumentOutOfRangeException>(
            () => _model.Normal("too many", 0, 1, new Dimension("group", Array.MaxLength)));
        Assert.Equal(1, _model.Compile().Dimension);
    }

    [Fact]
    public void Data_must_match_the_length_of_its_distribution()
    {
        var mean = _model.Normal("mean", 0, 1, new Dimension("group", 3));

        Assert.Throws<ArgumentException>(() => _model.Normal("y", mean, 1, observed: new double[] { 1, 2 }));
    }

    [Fact]
    public void Data_the_distribution_does_not_allow_is_rejected()
    {
        Assert.Throws<ArgumentException>(() => _model.Normal("y", 0, 1, observed: double.NaN));
        Assert.Throws<ArgumentException>(() => _model.Observe("y", new HalfNormal(1), -1));
        Assert.Throws<ArgumentException>(() => _model.Observe("y", new LogNormal(0, 1), 0));
        Assert.Throws<ArgumentException>(() => _model.BetaBinomial("y", 10, 0.5, 5, observed: 11));
        Assert.Throws<ArgumentException>(() => _model.Binomial("y", 10.5, 0.5, observed: 4));
        Assert.Throws<ArgumentException>(() => _model.Binomial("y", double.NaN, 0.5, observed: 4));
        Assert.Throws<ArgumentException>(() => _model.Binomial("y", 10, 0.5, observed: 2.5));
        Assert.Throws<ArgumentException>(() => _model.Binomial("y", 10, 0.5, observed: -1));
        Assert.Throws<ArgumentException>(() => _model.Binomial("y", 10, 0.5, observed: 11));
    }

    [Fact]
    public void A_rejected_variable_leaves_the_model_unchanged()
    {
        _model.Normal("x", 0, 1);
        var before = _model.Compile().Evaluate([0.5], new double[1]);

        Assert.Throws<ArgumentException>(() => _model.Binomial("y", 10, 0.5, observed: 11));
        Assert.Throws<ArgumentException>(() => _model.Normal("x", 0, 1));

        var after = _model.Compile();
        Assert.Equal(1, after.Dimension);
        Assert.Equal(before, after.Evaluate([0.5], new double[1]));
    }

    [Fact]
    public void Whole_number_parameters_cannot_be_sampled() =>
        Assert.Throws<ArgumentException>(() => _model.Parameter("count", new Binomial(10, 0.5)));

    [Fact]
    public void A_model_without_parameters_cannot_be_sampled() =>
        Assert.Throws<InvalidOperationException>(() => _model.Sample());

    [Fact]
    public void A_model_that_allows_no_value_says_so()
    {
        var x = _model.Normal("x", 0, 1);
        _model.Normal("y", 0, -Exp(x), observed: 1);

        Assert.Contains(
            "finite log density",
            Assert.Throws<InvalidOperationException>(() => _model.Sample()).Message,
            StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0, 1000, 4, 0.8)]
    [InlineData(1000, -1, 4, 0.8)]
    [InlineData(1000, 1000, 0, 0.8)]
    [InlineData(1000, 1000, 4, 1)]
    public void Settings_out_of_range_are_rejected(int draws, int tune, int chains, double targetAccept)
    {
        _model.Normal("x", 0, 1);

        Assert.Throws<ArgumentOutOfRangeException>(() => _model.Sample(draws, tune, chains, targetAccept));
    }

    [Fact]
    public void Extracted_draws_are_independent_copies_in_chain_order()
    {
        _model.Normal("x", 0, 1, new Dimension("group", 2));
        var fit = _model.Sample(draws: 10, tune: 20, chains: 2, seed: 1);
        var x = fit["x"];
        var chains = x.ByChain(1);
        var draws = x.Draws(1);

        Assert.Equal(chains[0], draws[..10]);
        Assert.Equal(chains[1], draws[10..]);
        Assert.NotEqual(x.Draws(0), draws);
        draws[0] = double.NaN;
        chains[1][0] = double.NaN;
        Assert.All(fit.Keep("x")["x"].Draws(1), static value => Assert.True(double.IsFinite(value)));
        Assert.Throws<ArgumentOutOfRangeException>(() => x.Draws(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => x.Draws(2));
    }

    [Fact]
    public void Draw_storage_checks_vector_sizes_before_allocating()
    {
        var vector = _model.Normal("x", 0, 1, new Dimension("group", 2));
        Assert.Throws<OverflowException>(
            () => VariableDraws.Allocate([new TrackedVariable("x", vector)], 1, (int.MaxValue / 2) + 1));
    }

    [Fact]
    public void The_table_names_each_element()
    {
        _model.Normal("x", 0, 1, new Dimension("group", 2));
        var table = _model.Sample(draws: 50, tune: 50, seed: 1).ToString();

        Assert.Contains("x[0]", table, StringComparison.Ordinal);
        Assert.Contains("x[1]", table, StringComparison.Ordinal);
        Assert.Contains("4 chains of 50 draws", table, StringComparison.Ordinal);
    }
}
