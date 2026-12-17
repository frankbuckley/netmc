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
    public void LogGamma(double x, double expected) => AssertClose(expected, SpecialFunctions.LogGamma(x));

    [Theory]
    [InlineData(0.001, -1000.5755719318103)]
    [InlineData(0.5, -1.9635100260214235)]
    [InlineData(1, -0.5772156649015329)]
    [InlineData(1.5, 0.03648997397857652)]
    [InlineData(9.99, 2.250700372831201)]
    [InlineData(10, 2.251752589066721)]
    [InlineData(123.456, 4.811829323828985)]
    [InlineData(1e6, 13.81551005796419)]
    public void Digamma(double x, double expected) => AssertClose(expected, SpecialFunctions.Digamma(x));

    [Theory]
    [InlineData(1e-18, 1e-18)]
    [InlineData(1e-10, 9.999999999500001e-11)]
    [InlineData(-1e-5, -1.0000050000333335e-5)]
    [InlineData(0.3, 0.262364264467491)]
    [InlineData(-0.75, -1.3862943611198906)]
    [InlineData(50, 3.9318256327243257)]
    public void LogOnePlus(double x, double expected) =>
        Assert.Equal(1, SpecialFunctions.LogOnePlus(x) / expected, 1e-15);

    [Fact]
    public void Normal() => AssertLogDensity(
        new Normal(1.5, 0.7),
        [-1, 1.5, 4.2],
        [-6.939814609674104, -0.5622635892659402, -8.001039099470024]);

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
