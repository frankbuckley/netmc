using static NetMC.Functions;

namespace NetMC.Tests;

public class GaussianProcessTests
{
    /// <summary>The prior covariance between two heights of the curve should be the kernel's.</summary>
    [Theory]
    [InlineData(1.5)]
    [InlineData(2.75)]
    [InlineData(4)]
    public void Rule_of_thumb_reproduces_the_kernel_across_its_length_scales(double lengthScale)
    {
        var approximation = Hsgp.ForDomain(0, 10, shortest: 1.5, longest: 4);

        AssertCovariance(approximation, lengthScale, amplitude: 1, tolerance: 0.01);
    }

    [Fact]
    public void More_waves_reproduce_the_kernel_closely() =>
        AssertCovariance(new Hsgp(5, 12, 30), lengthScale: 1.8, amplitude: 1.3, tolerance: 1e-9);

    /// <summary>Exact Gaussian process regression, from NumPy, for a known kernel and noise.</summary>
    [Fact]
    public void Curve_through_noisy_points_has_the_exact_posterior()
    {
        var model = new Model();
        var curve = model.GaussianProcess("curve", new Hsgp(5, 12, 30), lengthScale: 1.8, amplitude: 1.3);
        model.Normal(
            "y",
            curve.At(0.5, 1.5, 2, 4, 6.5, 7, 9.5),
            0.3,
            observed: new double[] { 0.3, 1.1, 1.4, -0.6, -1.2, -0.9, 0.8 });
        model.Deterministic("between", curve.At(1, 3, 5.5, 8.5));
        var between = model.Sample(draws: 2000, seed: 1)["between"];

        double[] means = [0.8021264660167491, 0.6313758729758567, -1.4273447209751684, 0.2569577053713869];
        double[] sds = [0.2138117670402554, 0.31263472907820766, 0.416879420681248, 0.4476806253968407];

        for (var i = 0; i < means.Length; i++)
        {
            SamplingTests.AssertPosterior(between, means[i], sds[i], element: i);
        }
    }

    [Fact]
    public void Repeated_inputs_share_wave_rows_and_match_the_full_matrix()
    {
        double[] inputs = [2, -0.0, 2, 1, 0, 2, 1, Math.BitIncrement(1), 1];
        double[] position = [0.2, -0.4, 0.1, 0.5, -0.75, 1.2];
        var approximation = new Hsgp(1, 3, position.Length);
        var weights = new ParameterExpr(0, position.Length);
        var curve = new GaussianProcess(approximation, weights);
        var full = Dot(approximation.WavesAt(inputs), weights);
        var shared = curve.At(inputs);
        Array.Fill(inputs, 0.0);

        // Signed zeros agree, but adjacent floating-point numbers remain distinct.
        var gather = Assert.IsType<GatherExpr>(shared);
        Assert.Equal(4, Assert.IsType<DotExpr>(gather.Inputs[0]).Length);

        var expected = Evaluate(full);
        var actual = Evaluate(shared);
        Assert.Equal(expected.Heights, actual.Heights);
        Assert.All(actual.Gradient, (value, i) => Assert.Equal(expected.Gradient[i], value, 1e-12));

        (double[] Heights, double[] Gradient) Evaluate(Expr heights)
        {
            double[] factors = [3, 1, -2, 4, 5, 1, -1, 3, 2];
            var evaluator = new GraphEvaluator(Sum(heights * factors), heights);
            var gradient = new double[position.Length];
            evaluator.Forward(position);
            evaluator.Backward(gradient);
            return (evaluator.Value(1).ToArray(), gradient);
        }
    }

    [Fact]
    public void Distinct_or_nearly_distinct_inputs_need_no_index()
    {
        var curve = new Model().GaussianProcess("curve", new Hsgp(5, 6, 10), 2, 1);

        Assert.IsType<DotExpr>(curve.At(2));
        Assert.IsType<DotExpr>(curve.At(1, 2, 3));
        Assert.IsType<DotExpr>(curve.At(3, 1, 2));
        Assert.IsType<DotExpr>(curve.At(2, 1, 2, 3, 4));
    }

    [Fact]
    public void A_transform_sees_each_distinct_input_once_in_order_of_first_appearance()
    {
        var curve = new Model().GaussianProcess("curve", new Hsgp(5, 6, 10), 2, 1);
        double[] ages = [3, 1, 2, 4, 1];
        var calls = 0;
        var values = curve.At(ages, (age, height) =>
        {
            calls++;
            Assert.Equal([3.0, 1, 2, 4], Assert.IsType<Constant>(age).Values.ToArray());
            Assert.Equal(age.Length, height.Length);
            return age;
        });

        Assert.Equal(1, calls);
        Assert.Equal(ages, Assert.IsType<Constant>(values).Values.ToArray());
        Assert.Throws<ArgumentException>("transform", () => curve.At(ages, static (_, h) => Sum(h)));
        Assert.Throws<ArgumentException>("transform", () => curve.At([1, 2], static (_, _) => null!));
    }

    [Fact]
    public void Sharing_curve_values_at_repeated_ages_preserves_the_likelihood_and_gradient()
    {
        // The growth example has one score per child, including different scores at the same age.
        int[] monthOfChild = [2, 0, 2, 1, 0];
        int[] scores = [0, 7, 10, 4, 2];
        double[] months = [24, 25, 26];
        double[] ages = [26, 24, 26, 25, 24];
        var manual = Compile(manualIndex: true);
        var automatic = Compile(manualIndex: false);
        double[] position = [0.2, 0.3, -0.4, 0.1, 0.5, -0.75, 1.2, Math.Log(5)];
        var expected = new double[manual.Dimension];
        var actual = new double[automatic.Dimension];

        var logDensity = manual.Evaluate(position, expected);
        Assert.True(double.IsFinite(logDensity));
        Assert.All(expected, static value => Assert.True(double.IsFinite(value)));
        Assert.Equal(logDensity, automatic.Evaluate(position, actual), 1e-12);
        Assert.All(actual, (value, i) => Assert.Equal(expected[i], value, 1e-12));

        ILogDensity Compile(bool manualIndex)
        {
            var model = new Model();
            var intercept = model.Normal("intercept", 0, 1);
            var slope = model.Normal("slope", 0, 1);
            var amplitude = model.HalfNormal("amplitude", 1);
            var curve = model.GaussianProcess("curve", new Hsgp(25, 5, 4), 2, amplitude);
            var concentration = model.LogNormal("concentration", 1, 1);
            var mean = manualIndex ? Share(months, curve.At(months))[monthOfChild] : curve.At(ages, Share);
            model.BetaBinomial("score", 10, mean, concentration, observed: scores);
            return model.Compile();

            Expr Share(Expr age, Expr height) => Sigmoid(intercept + (slope * (age - 25)) + height);
        }
    }

    [Fact]
    public void Rule_of_thumb_covers_the_domain_with_room_at_the_ends()
    {
        var shortLengths = Hsgp.ForDomain(20, 100, shortest: 5, longest: 10);
        var longLengths = Hsgp.ForDomain(20, 100, shortest: 5, longest: 30);

        Assert.Equal((60, 48, 17), (shortLengths.Centre, shortLengths.HalfWidth, shortLengths.Waves));
        Assert.Equal((60, 96, 34), (longLengths.Centre, longLengths.HalfWidth, longLengths.Waves));
    }

    [Fact]
    public void Inputs_outside_the_interval_are_rejected()
    {
        var curve = new Model().GaussianProcess("curve", new Hsgp(5, 6, 10), 2, 1);

        Assert.Equal(2, curve.At(-1, 11).Length);
        Assert.Throws<ArgumentOutOfRangeException>(() => curve.At(-1.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => curve.At(11.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => curve.At(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("inputs", () => curve.At(2, 2, 12, 12));
        Assert.Throws<ArgumentOutOfRangeException>("inputs", () => curve.At(2, 2, double.NaN, double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("inputs", () => curve.At([]));
    }

    /// <summary>Here 24.9 - 5.6 rounds to just below 19.3.</summary>
    [Fact]
    public void Rounding_does_not_push_the_ends_outside_the_interval()
    {
        var curve = new Model().GaussianProcess("curve", new Hsgp(24.9, 5.6, 10), 2, 1);

        Assert.Equal(4, curve.At(24.9 - 5.6, 19.3, 30.5, 24.9 + 5.6).Length);
    }

    [Fact]
    public void A_wide_interval_still_has_the_right_wave_heights()
    {
        var approximation = new Hsgp(0, 1e308, 2);
        var matrix = approximation.WavesAt([-1e308, 0, 1e308]);

        Assert.Equal([0.0, 0.0], matrix.Row(0).ToArray());
        Assert.Equal(1, matrix.Row(1)[0] * 1e154, 1e-14);
        Assert.Equal(0, matrix.Row(1)[1] * 1e154, 1e-14);
        Assert.Equal([0.0, 0.0], matrix.Row(2).ToArray());
        Assert.Equal(1e308, Hsgp.ForDomain(9e307, 1.1e308, 1e307, 2e307).Centre);
    }

    [Fact]
    public void Invalid_fixed_scales_do_not_register_a_curve()
    {
        var model = new Model();
        var approximation = new Hsgp(5, 6, 10);
        Assert.Throws<ArgumentOutOfRangeException>("lengthScale", () => model.GaussianProcess("f", approximation, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>("amplitude", () => model.GaussianProcess("f", approximation, 1, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Hsgp(0, double.Epsilon, 2));
        Assert.Equal(1, model.GaussianProcess("f", approximation, 1, 1).At(5).Length);
    }

    [Fact]
    public void Impossible_geometry_is_rejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new Hsgp(0, 0, 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Hsgp(double.NaN, 1, 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Hsgp(0, 1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Hsgp.ForDomain(10, 0, 1, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => Hsgp.ForDomain(0, 10, 2, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => Hsgp.ForDomain(0, 10, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>("centre", () => Hsgp.ForDomain(double.NaN, 10, 1, 2));
        Assert.Throws<ArgumentOutOfRangeException>("halfWidth", () => Hsgp.ForDomain(0, 10, 1, double.PositiveInfinity));
        Assert.Throws<ArgumentOutOfRangeException>("shortest", () => Hsgp.ForDomain(0, 1e6, 1e-6, 1));
    }

    private static void AssertCovariance(Hsgp approximation, double lengthScale, double amplitude, double tolerance)
    {
        double[] inputs = [0, 0.7, 2.2, 5, 8.1, 10];
        var waves = approximation.WavesAt(inputs);
        var scales = Assert.IsType<Constant>(approximation.WeightScales(lengthScale, amplitude));

        for (var i = 0; i < inputs.Length; i++)
        {
            for (var j = 0; j < inputs.Length; j++)
            {
                var actual = 0.0;

                for (var wave = 0; wave < approximation.Waves; wave++)
                {
                    actual += waves.Row(i)[wave] * waves.Row(j)[wave] * scales.Values[wave] * scales.Values[wave];
                }

                var distance = (inputs[i] - inputs[j]) / lengthScale;
                Assert.Equal(amplitude * amplitude * Math.Exp(-0.5 * distance * distance), actual, tolerance);
            }
        }
    }
}
