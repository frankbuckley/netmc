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
        ["sum"] = () => Sum(s_x) * s_x,
        ["one element"] = () => s_x[1] * s_x,
        ["elements, with one repeated"] = () => s_x[[2, 0, 2, 2]] * new double[] { 1, 2, 3, 4 },
        ["an expression used twice"] = () => Exp(s_x * s_s) * Log(s_x * s_s),
        ["normal"] = () => new Normal(s_x, s_s).LogDensity(s_data),
        ["half-normal"] = () => new HalfNormal(s_s).LogDensity(s_x),
        ["beta"] = () => new Beta(s_x, s_s).LogDensity(new double[] { 0.1, 0.5, 0.9 }),
        ["beta, as a prior"] = () => new Beta(s_s, 2).LogDensity(s_x),
        ["binomial"] = () => new Binomial(10, s_x).LogDensity(new[] { 0, 4, 10 }),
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
        var evaluator = new GraphEvaluator(Sum(new Normal(s_x, s_s).LogDensity(s_data)));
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
