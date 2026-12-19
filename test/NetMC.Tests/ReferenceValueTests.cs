using System.Numerics;

namespace NetMC.Tests;

/// <summary>Checks numeric functions against values from Python's math module and SciPy.</summary>
public class ReferenceValueTests
{
    [Theory]
    [InlineData(0.001, 6.907178885383854)]
    [InlineData(0.5, 0.5723649429247004)]
    [InlineData(1, 0)]
    [InlineData(1.5, -0.12078223763524543)]
    [InlineData(2, 0)]
    [InlineData(2.5, 0.2846828704729196)]
    [InlineData(9.99, 12.779315214350197)]
    [InlineData(10, 12.801827480081467)]
    [InlineData(123.456, 469.60554712992956)]
    [InlineData(1e6, 12815504.569147611)]
    public void LogGamma(double x, double expected)
    {
        // Enough elements to fill a vector and leave some over.
        var actual = new double[Vector<double>.Count + 1];
        SpecialFunctions.LogGamma([.. Enumerable.Repeat(x, actual.Length)], actual);

        Assert.All(actual, value => AssertClose(expected, value));
    }

    [Theory]
    [InlineData(0.001, -1000.5755719318103)]
    [InlineData(0.5, -1.9635100260214235)]
    [InlineData(1, -0.5772156649015329)]
    [InlineData(1.5, 0.03648997397857652)]
    [InlineData(9.99, 2.250700372831201)]
    [InlineData(10, 2.251752589066721)]
    [InlineData(123.456, 4.811829323828985)]
    [InlineData(1e6, 13.81551005796419)]
    public void Digamma(double x, double expected)
    {
        var actual = new double[Vector<double>.Count + 1];
        SpecialFunctions.Digamma([.. Enumerable.Repeat(x, actual.Length)], actual);

        Assert.All(actual, value => AssertClose(expected, value));
    }

    /// <summary>Compared with the sum of the logs of x, x + 1, ... x + n - 1, and the sum of their reciprocals.</summary>
    [Theory]
    [InlineData(0.001, 3, -6.2131087230474575, 1001.4987511239385)]
    [InlineData(0.5, 1, -0.6931471805599453, 2)]
    [InlineData(2.3, 60, 193.82130279448793, 3.5238743932747307)]
    [InlineData(9.99, 7, 17.864512788435682, 0.5522068966016814)]
    [InlineData(10, 7, 17.870032625999205, 0.5517607392607392)]
    [InlineData(123.456, 810, 4978.244510341629, 2.0265287640767338)]
    [InlineData(1e6, 50, 690.7767528780017, 4.99987750404235e-05)]
    [InlineData(1e12, 60, 1657.861266957483, 5.999999999823e-11)]
    [InlineData(1e16, 60, 2210.4816892742842, 5.999999999999982e-15)]
    [InlineData(1e20, 60, 2763.1021115928547, 6e-19)]
    [InlineData(1000, 3, 20.726263339942168, 0.002997004991016967)]
    [InlineData(5, 0, 0, 0)]
    [InlineData(0, 0, 0, 0)]
    [InlineData(0, 2, double.NegativeInfinity, double.NaN)]
    [InlineData(-0.5, 2, double.NaN, double.NaN)]
    [InlineData(-0.5, 0, double.NaN, double.NaN)]
    public void LogRisingPower(double x, double n, double expected, double expectedDerivative)
    {
        var length = Vector<double>.Count + 1;
        double[] xs = [.. Enumerable.Repeat(x, length)];
        double[] ns = [.. Enumerable.Repeat(n, length)];
        var actual = new double[length];
        var derivative = new double[length];
        SpecialFunctions.LogRisingPower(xs, ns, actual);
        SpecialFunctions.LogRisingPowerDerivative(xs, ns, derivative);

        Assert.All(actual, value => AssertRelativelyClose(expected, value));
        Assert.All(derivative, value => AssertRelativelyClose(expectedDerivative, value));
    }

    [Fact]
    public void Gamma_functions_handle_the_edges_of_their_range()
    {
        double[] x = [0, double.PositiveInfinity, -1.5, double.NaN, 1e-300, 1e300];
        var logGamma = new double[x.Length];
        var digamma = new double[x.Length];
        SpecialFunctions.LogGamma(x, logGamma);
        SpecialFunctions.Digamma(x, digamma);

        Assert.Equal([double.PositiveInfinity, double.PositiveInfinity, double.NaN, double.NaN], logGamma[..4]);
        Assert.Equal(1, logGamma[4] / 690.7755278982137, 1e-14);
        Assert.Equal(1, logGamma[5] / 6.897755278982137e302, 1e-14);
        Assert.Equal([double.NaN, double.PositiveInfinity, double.NaN, double.NaN], digamma[..4]);
        Assert.Equal(1, digamma[4] / -1e300, 1e-14);
        Assert.Equal(1, digamma[5] / 690.7755278982137, 1e-14);
    }

    [Theory]
    [InlineData(1e-18, 1e-18)]
    [InlineData(1e-10, 9.999999999500001e-11)]
    [InlineData(-1e-5, -1.0000050000333335e-5)]
    [InlineData(0.3, 0.262364264467491)]
    [InlineData(-0.75, -1.3862943611198906)]
    [InlineData(50, 3.9318256327243257)]
    public void LogOnePlus(double x, double expected) =>
        Assert.Equal(1, SpecialFunctions.LogOnePlus(x) / expected, 1e-15);

    /// <summary>Python's math.expm1.</summary>
    [Theory]
    [InlineData(1e-300, 1e-300)]
    [InlineData(-1e-12, -9.999999999995e-13)]
    [InlineData(1e-10, 1.00000000005e-10)]
    [InlineData(3e-5, 3.0000450004500034e-5)]
    [InlineData(-0.5, -0.3934693402873666)]
    [InlineData(0.75, 1.1170000166126746)]
    [InlineData(-40, -1)]
    [InlineData(3, 19.085536923187668)]
    [InlineData(700, 1.0142320547350045e304)]
    public void ExpMinusOne(double x, double expected) =>
        Assert.Equal(1, SpecialFunctions.ExpMinusOne(x) / expected, 1e-15);

    [Fact]
    public void Normal() => AssertLogDensity(
        new Normal(1.5, 0.7),
        [-1, 1.5, 4.2],
        [-6.939814609674104, -0.5622635892659402, -8.001039099470024]);

    [Fact]
    public void LogNormal() => AssertLogDensity(
        new LogNormal(1.5, 0.7),
        [0.2, 1, 7.5],
        [-8.818748259773201, -2.858181956612879, -2.847702447117948]);

    [Fact]
    public void HalfNormal() => AssertLogDensity(
        new HalfNormal(2.5),
        [0, 0.4, 6],
        [-1.1420820845188826, -1.1548820845188825, -4.022082084518882]);

    [Fact]
    public void Beta() => AssertLogDensity(
        new Beta(2.5, 0.8),
        [0.01, 0.4, 0.97],
        [-6.355389182789459, -0.7219149440360564, 1.205978797258911]);

    [Fact]
    public void Binomial() => AssertLogDensity(
        new Binomial(12, 0.3),
        [0, 4, 12],
        [-4.280099327264789, -1.4647330062449155, -14.447673651911234]);

    [Fact]
    public void Binomial_keeps_rare_events_when_one_minus_p_rounds_to_one()
    {
        // For n trials with p = 1/n, both P(0) and P(1) approach exp(-1) with error of order 1/n.
        AssertLogDensity(new Binomial(1e20, 1e-20), [0, 1], [-1, -1]);
    }

    [Fact]
    public void Binomial_counts_either_successes_or_failures_without_cancellation()
    {
        // At p = 1 - 1/n the number of failures has the same distribution.
        const double Trials = 1L << 50;
        AssertLogDensity(new Binomial(Trials, 1 - (1 / Trials)), [Trials, Trials - 1], [-1, -1]);
    }

    [Fact]
    public void BetaBinomial() => AssertLogDensity(
        new BetaBinomial(12, 0.3, 4.5),
        [0, 4, 12],
        [-2.0667954414845324, -2.1634866177775756, -5.832611936741003]);

    /// <summary>The difference from the binomial, -1.4647330062449126, shrinks with the concentration.</summary>
    [Theory]
    [InlineData(1e3, -1.4707008847352976)]
    [InlineData(1e8, -1.4647330662449094)]
    [InlineData(1e12, -1.4647330062509127)]
    [InlineData(1e16, -1.4647330062449133)]
    public void BetaBinomial_becomes_binomial_as_the_concentration_grows(double concentration, double expected)
    {
        var logDensity = Assert.IsType<Constant>(new BetaBinomial(12, 0.3, concentration).LogDensity(4));

        // The terms are near 12 log(concentration), or 442 at most, so they round by about 1e-13.
        Assert.Equal(expected, logDensity.Values[0], 5e-13);
    }

    [Theory]
    [InlineData(0.02, 3)]
    [InlineData(0.6, 40)]
    public void BetaBinomial_probabilities_add_up_to_1(double mean, double concentration)
    {
        double[] counts = [.. Enumerable.Range(0, 101)];

        var logProbabilities = Assert.IsType<Constant>(new BetaBinomial(100, mean, concentration).LogDensity(counts));

        Assert.Equal(1, logProbabilities.Values.ToArray().Sum(Math.Exp), 1e-12);
    }

    /// <summary>The first numbers from state (1, 2, 3, 4), as in the tests of Rust's rand_xoshiro.</summary>
    [Fact]
    public void Xoshiro256PlusPlus()
    {
        var random = new RandomSource(1, 2, 3, 4);

        Assert.Equal(41943041UL, random.NextUInt64());
        Assert.Equal(58720359UL, random.NextUInt64());
        Assert.Equal(3588806011781223UL, random.NextUInt64());
        Assert.Equal(3591011842654386UL, random.NextUInt64());
    }

    private static void AssertRelativelyClose(double expected, double actual)
    {
        if (double.IsFinite(expected))
        {
            Assert.Equal(expected, actual, 1e-14 * Math.Abs(expected));
        }
        else
        {
            Assert.Equal(expected, actual);
        }
    }

    private static void AssertLogDensity(Distribution distribution, double[] values, double[] expected)
    {
        var actual = Assert.IsType<Constant>(distribution.LogDensity(values));

        for (var i = 0; i < expected.Length; i++)
        {
            AssertClose(expected[i], actual.Values[i]);
        }
    }

    private static void AssertClose(double expected, double actual) =>
        Assert.Equal(expected, actual, 4e-15 * Math.Max(4, Math.Abs(expected)));
}
