using static NetMC.Functions;

namespace NetMC.Tests;

/// <summary>Checks each derivative against the slope between two nearby points.</summary>
public class GradientTests
{
    // Two parameters, x of length 3 and s of length 1, at values that suit every function below.
    private static readonly ParameterExpr s_x = new(offset: 0, length: 3);
    private static readonly ParameterExpr s_s = new(offset: 3, length: 1);
    private static readonly double[] s_position = [0.3, 0.8, 0.55, 0.6];
    private static readonly double[] s_data = [2.0, -1.0, 0.5];
    private static readonly int[] s_counts = [0, 4, 10];
    private static readonly Matrix s_matrix = new(new double[,] { { 1, 2, -1 }, { 0.5, 0, 3 } });

    private static readonly Dictionary<string, Func<Expr>> s_expressions = new()
    {
        ["add"] = () => s_x + s_data,
        ["add, scalar on the left"] = () => s_s + s_x,
        ["add, scalar on the right"] = () => s_x + s_s,
        ["subtract"] = () => s_s - s_x,
        ["negate"] = () => -s_x,
        ["multiply"] = () => s_x * s_data,
        ["multiply, scalar on the left"] = () => s_s * s_x,
        ["multiply, scalar on the right"] = () => s_x * s_s,
        ["divide"] = () => s_x / s_s,
        ["divide, scalar on the left"] = () => s_s / s_x,
        ["square"] = () => Square(s_x),
        ["exp"] = () => Exp(s_x),
        ["log"] = () => Log(s_x),
        ["log(1 - x)"] = () => LogOneMinus(s_x),
        ["sigmoid"] = () => Sigmoid(s_x),
        ["log sigmoid"] = () => LogSigmoid(s_x) + LogSigmoid(-s_x),
        ["log gamma"] = () => LogGamma(s_x),
        ["log of a power"] = () => LogPower(s_x, 3 * s_s) + LogPower(s_s, s_x),
        ["log of a power of 1 - x"] = () => LogPower(s_x, 3 * s_s, complement: true),
        ["log of a power of an exponential"] = () => LogPower(Exp(s_s), s_x),
        ["log of a rising power"] = () => LogRisingPower(s_x, 3 * s_s) + LogRisingPower(20 * s_s, s_x),
        ["logit"] = () => Logit(s_x),
        ["logit of a sigmoid"] = () => Logit(Sigmoid(s_x)),
        ["1 - sigmoid"] = () => OneMinus(Sigmoid(s_x)),
        ["functions of an indexed sigmoid"] = () =>
            Log(Sigmoid(s_x)[[2, 0, 2, 1]]) * OneMinus(Sigmoid(s_x)[1]) * Logit(Sigmoid(s_x)[[0, 1]][1]),
        ["sum"] = () => Sum(s_x) * s_x,
        ["matrix product"] = () => Dot(s_matrix, s_x) * Dot(s_matrix, s_s * s_x),
        ["one element"] = () => s_x[1] * s_x,
        ["elements, with one repeated"] = () => s_x[[2, 0, 2, 2]] * new double[] { 1, 2, 3, 4 },
        ["an expression used twice"] = () => Exp(s_x * s_s) * Log(s_x * s_s),
        ["normal"] = () => new Normal(s_x, s_s).LogDensity(s_data),
        ["log-normal"] = () => new LogNormal(s_x, s_s).LogDensity(new double[] { 0.2, 1, 7.5 }),
        ["log-normal, as a prior"] = () => new LogNormal(0.5, s_s).LogDensity(s_x),
        ["half-normal"] = () => new HalfNormal(s_s).LogDensity(s_x),
        ["beta"] = () => new Beta(s_x, s_s).LogDensity(new double[] { 0.1, 0.5, 0.9 }),
        ["beta, as a prior"] = () => new Beta(s_s, 2).LogDensity(s_x),
        ["binomial"] = () => new Binomial(10, s_x).LogDensity(new[] { 0, 4, 10 }),
        ["beta-binomial"] = () => new BetaBinomial(10, s_x, 5 * s_s).LogDensity(new[] { 0, 4, 10 }),
        ["beta-binomial, from logits"] = () => new BetaBinomial(10, Sigmoid(s_s), Exp(s_x)).LogDensity(new[] { 0, 4, 10 }),
        ["Gaussian process"] = () => new Hsgp(5, 6, 8).WeightScales(s_x[0], s_s),
        ["Gaussian process at a repeated input"] = () => new GaussianProcess(new Hsgp(0, 2, 3), s_x).At(1, 1, 1, 1),
    };

    public static TheoryData<string> Expressions => [.. s_expressions.Keys];

    [Theory]
    [MemberData(nameof(Expressions))]
    public void Gradient_matches_finite_differences(string name)
    {
        // Different weights for each element stop errors that would cancel in a plain sum from hiding.
        var expression = s_expressions[name]();
        double[] weights = [.. Enumerable.Range(1, expression.Length).Select(i => 1.0 / i)];
        var evaluator = new GraphEvaluator(Sum(expression * weights));

        var gradient = new double[s_position.Length];
        evaluator.Forward(s_position);
        evaluator.Backward(gradient);

        for (var i = 0; i < s_position.Length; i++)
        {
            const double Step = 1e-5;
            var slope = (ValueAt(i, Step) - ValueAt(i, -Step)) / (2 * Step);
            Assert.Equal(slope, gradient[i], 1e-7 * Math.Max(1, Math.Abs(slope)));
        }

        double ValueAt(int index, double change)
        {
            var moved = (double[])s_position.Clone();
            moved[index] += change;
            evaluator.Forward(moved);
            return evaluator.Value(0)[0];
        }
    }

    [Fact]
    public void Evaluating_again_does_not_add_to_the_last_gradient()
    {
        var evaluator = new GraphEvaluator(Sum(Square(s_x)));
        var first = new double[4];
        var second = new double[4];

        evaluator.Forward(s_position);
        evaluator.Backward(first);
        evaluator.Forward(s_position);
        evaluator.Backward(second);

        Assert.Equal(first, second);
    }

#if DEBUG
    [Fact(Skip = "Only optimised builds avoid allocating. Run the tests with -c Release.")]
#else
    [Fact]
#endif
    public void Evaluating_does_not_allocate()
    {
        var evaluator = new GraphEvaluator(
            Sum(new Normal(s_x, s_s).LogDensity(s_data))
            + Sum(new BetaBinomial(10, Sigmoid(s_x), Exp(s_s)).LogDensity(s_counts))
            + Sum(new Binomial(10, s_x).LogDensity(s_counts))
            + Sum(LogGamma(Dot(s_matrix, s_x))));
        var gradient = new double[4];
        evaluator.Forward(s_position);
        evaluator.Backward(gradient);

        var before = GC.GetAllocatedBytesForCurrentThread();
        evaluator.Forward(s_position);
        evaluator.Backward(gradient);

        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
    }

    [Fact]
    public void A_long_chain_of_arithmetic_does_not_overflow_the_stack()
    {
        Expr expression = s_s;

        for (var i = 0; i < 100_000; i++)
        {
            expression += 1;
        }

        var evaluator = new GraphEvaluator(expression);
        evaluator.Forward(s_position);

        Assert.Equal(100_000.6, evaluator.Value(0)[0], 1e-6);
    }

    [Theory]
    [InlineData(-800)]
    [InlineData(800)]
    public void Logs_of_probabilities_stay_finite_when_the_probability_rounds_to_0_or_1(double logit)
    {
        var parameter = new ParameterExpr(0, 1);
        var probability = Sigmoid(parameter);
        var evaluator = new GraphEvaluator(Log(probability) + LogOneMinus(probability));
        var gradient = new double[1];

        evaluator.Forward([logit]);
        evaluator.Backward(gradient);

        Assert.Equal(-800, evaluator.Value(0)[0], 1e-9);
        Assert.Equal(-Math.Sign(logit), gradient[0], 1e-9);
    }

    [Theory]
    [InlineData(-800)]
    [InlineData(800)]
    public void A_beta_binomial_rare_event_keeps_its_log_probability_and_slope(double logit)
    {
        // For two trials with concentration 5, P(one success) = (5/3) p (1 - p).
        var parameter = new ParameterExpr(0, 1);
        var evaluator = new GraphEvaluator(new BetaBinomial(2, Sigmoid(parameter), 5).LogDensity(1));
        var gradient = new double[1];

        evaluator.Forward([logit]);
        evaluator.Backward(gradient);

        Assert.Equal(Math.Log(5.0 / 3) - Math.Abs(logit), evaluator.Value(0)[0], 1e-12);
        Assert.Equal(-Math.Sign(logit), gradient[0], 1e-12);
    }

    [Theory]
    [InlineData(-50)]
    [InlineData(50)]
    public void Beta_binomial_stays_finite_when_the_mean_rounds_to_0_or_1(double logit)
    {
        var parameter = new ParameterExpr(0, 1);
        var evaluator = new GraphEvaluator(new BetaBinomial(10, Sigmoid(parameter), 5).LogDensity(4));
        var gradient = new double[1];

        evaluator.Forward([logit]);
        evaluator.Backward(gradient);

        // The log of a probability near 0 or 1 is linear in its logit.
        Assert.InRange(evaluator.Value(0)[0], -55, -40);
        Assert.Equal(-Math.Sign(logit), gradient[0], 1e-9);
    }

    /// <summary>An index picks out each observation's group, and must not hide the sigmoid inside.</summary>
    [Theory]
    [InlineData(-800)]
    [InlineData(800)]
    public void Indexing_a_probability_does_not_round_its_logs(double logit)
    {
        var parameters = new ParameterExpr(0, 2);
        int[] groups = [1, 0, 1];

        foreach (var probability in new[] { Sigmoid(parameters)[1], Sigmoid(parameters)[groups][0], Sigmoid(parameters)[groups] })
        {
            var evaluator = new GraphEvaluator(
                Sum(Log(probability) + LogOneMinus(probability)), Logit(probability), OneMinus(OneMinus(probability)));
            var gradient = new double[2];

            evaluator.Forward([logit, logit]);
            evaluator.Backward(gradient);

            Assert.Equal(-800 * probability.Length, evaluator.Value(0)[0], 1e-9);
            Assert.Equal(-Math.Sign(logit) * probability.Length, gradient.Sum(), 1e-9);
            Assert.All(evaluator.Value(1).ToArray(), value => Assert.Equal(logit, value));
            Assert.All(evaluator.Value(2).ToArray(), value => Assert.Equal(logit > 0 ? 1 : 0, value));
        }
    }

    /// <summary>
    /// If every trial succeeds, the density rises to 1 as the probability does. It must not become 0 times infinity
    /// when the probability rounds to 1.
    /// </summary>
    [Theory]
    [InlineData(double.PositiveInfinity, 10)]
    [InlineData(double.NegativeInfinity, 0)]
    public void The_zero_power_of_a_zero_probability_is_one_even_after_rewriting(double logit, int successes)
    {
        var parameter = new ParameterExpr(0, 1);
        var evaluator = new GraphEvaluator(new Binomial(10, Sigmoid(parameter)).LogDensity(successes));
        var gradient = new double[1];

        evaluator.Forward([logit]);
        evaluator.Backward(gradient);

        Assert.Equal(0, evaluator.Value(0)[0], 1e-14);
        Assert.Equal(0, gradient[0]);
    }

    [Theory]
    [InlineData(10)]
    [InlineData(0)]
    public void Certain_outcomes_have_a_log_density_of_zero(int successes)
    {
        var parameter = new ParameterExpr(0, 1);
        var probability = successes == 0 ? Exp(parameter) : 1 - Exp(parameter);

        foreach (var distribution in new Distribution[] { new Binomial(10, probability), new BetaBinomial(10, probability, 5) })
        {
            var evaluator = new GraphEvaluator(distribution.LogDensity(successes));
            var gradient = new double[1];

            evaluator.Forward([-800]);
            evaluator.Backward(gradient);

            Assert.Equal(0, evaluator.Value(0)[0], 1e-14);
            Assert.Equal(0, gradient[0]);
        }
    }

    /// <summary>The sampler rejects a density that is not a number.</summary>
    [Theory]
    [InlineData(1.5, 10)]
    [InlineData(-0.5, 0)]
    public void Impossible_probabilities_have_no_density(double probability, int successes)
    {
        foreach (var distribution in new Distribution[] { new Binomial(10, probability), new BetaBinomial(10, probability, 5) })
        {
            Assert.Equal(double.NaN, Assert.IsType<Constant>(distribution.LogDensity(successes)).Values[0]);
        }
    }

    /// <summary>Derivatives are calculated in blocks, so this uses enough elements for several.</summary>
    [Fact]
    public void Every_element_of_a_long_vector_has_its_own_derivative()
    {
        double[] x = [.. Enumerable.Range(1, 600).Select(i => i / 100.0)];
        var parameters = new ParameterExpr(0, x.Length);
        double[] powers = [.. x.Select((_, i) => i % 2 == 0 ? 1.0 : 2.0)];

        AssertGradient(Log(parameters), (x, _) => 1 / x);
        AssertGradient(LogPower(parameters, powers), (x, n) => n / x);
        AssertGradient(LogRisingPower(parameters, powers), (x, n) => (1 / x) + ((n - 1) / (x + 1)));

        void AssertGradient(Expr expression, Func<double, double, double> derivative)
        {
            var evaluator = new GraphEvaluator(Sum(expression));
            var gradient = new double[x.Length];
            evaluator.Forward(x);
            evaluator.Backward(gradient);

            Assert.All(
                gradient.Select((value, i) => (value, derivative(x[i], powers[i]))),
                pair => Assert.Equal(pair.Item2, pair.value, 1e-12));
        }
    }

    [Fact]
    public void Indexing_twice_picks_elements_in_turn()
    {
        var evaluator = new GraphEvaluator(s_x[[2, 0, 1]][[1, 1, 0, 2]]);
        evaluator.Forward(s_position);

        Assert.Equal([s_position[0], s_position[0], s_position[2], s_position[1]], evaluator.Value(0).ToArray());
    }

    [Fact]
    public void Logit_undoes_sigmoid()
    {
        var evaluator = new GraphEvaluator(Logit(Sigmoid(s_x)));
        evaluator.Forward(s_position);

        Assert.Equal(s_position[..3], evaluator.Value(0).ToArray());
        Assert.Equal(Math.Log(0.25), Assert.IsType<Constant>(Logit(0.2)).Values[0], 1e-15);
    }

    [Fact]
    public void Matrix_product_adds_up_each_row()
    {
        var result = Assert.IsType<Constant>(Dot(s_matrix, new double[] { 1, 10, 100 }));

        Assert.Equal([-79, 300.5], result.Values.ToArray());
        Assert.Throws<ArgumentException>(() => Dot(s_matrix, new double[] { 1, 2 }));
        Assert.Throws<ArgumentException>(() => Dot(s_matrix, 1));
        Assert.Throws<ArgumentNullException>(() => Dot(s_matrix, null!));
        Assert.Throws<ArgumentNullException>(() => Dot(null!, 1));
    }

    [Fact]
    public void A_row_cannot_wrap_to_another_row()
    {
        var matrix = new Matrix(new double[,] { { 1, 2 } });

        Assert.Throws<ArgumentOutOfRangeException>(() => matrix.Row(int.MinValue));
        Assert.Throws<ArgumentOutOfRangeException>(() => matrix.Row(matrix.Rows));
    }

    [Fact]
    public void Constants_still_own_their_data_after_folding()
    {
        int[] counts = [1, 2];
        double[] data = [3, 4];
        Constant left = counts;
        Constant right = data;
        var sum = Assert.IsType<Constant>(left + right);

        counts[0] = 10;
        data[0] = 20;

        Assert.Equal([1.0, 2.0], left.Values.ToArray());
        Assert.Equal([3.0, 4.0], right.Values.ToArray());
        Assert.Equal([4.0, 6.0], sum.Values.ToArray());
    }

    [Fact]
    public void Arithmetic_on_constants_is_done_once()
    {
        Expr three = 3;

        var result = Assert.IsType<Constant>(Exp(three * new double[] { 0, 1 }) + 1);

        Assert.Equal(2, result.Values[0], 1e-12);
        Assert.Equal(Math.Exp(3) + 1, result.Values[1], 1e-12);
    }

    [Fact]
    public void Lengths_that_do_not_match_are_rejected()
    {
        var exception = Assert.Throws<ArgumentException>(() => s_x + new double[] { 1, 2 });

        Assert.Contains("lengths 3 and 2", exception.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(3)]
    public void An_index_outside_the_vector_is_rejected(int index) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => s_x[index]);
}
