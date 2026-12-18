namespace NetMC.Tests;

/// <summary>
/// Compares random draws with SciPy's quantiles. If q is the quantile for a probability p, a share p of the draws
/// should be at or below q.
/// </summary>
public class RandomDrawTests
{
    private const int Draws = 200_000;

    /// <summary>
    /// How many standard errors a share may be from its probability. Correct draws would exceed it by chance about
    /// once in 16,000 shares.
    /// </summary>
    private const double Tolerance = 4;

    [Theory]
    [InlineData(0.01, -3.1526957480816815)]
    [InlineData(0.1, -1.0631031310892007)]
    [InlineData(0.5, 1.5)]
    [InlineData(0.9, 4.063103131089201)]
    [InlineData(0.99, 6.1526957480816815)]
    public void Normal(double probability, double quantile) =>
        AssertShare(Draw(new Normal(1.5, 2)), probability, quantile);

    [Theory]
    [InlineData(0.01, 0.03760040852420783)]
    [InlineData(0.1, 0.3769840405652225)]
    [InlineData(0.5, 2.0234692505882452)]
    [InlineData(0.9, 4.934560880854416)]
    [InlineData(0.99, 7.727487910646701)]
    public void HalfNormal(double probability, double quantile) =>
        AssertShare(Draw(new HalfNormal(3)), probability, quantile);

    [Theory]
    [InlineData(0.01, 6.249855456579327)]
    [InlineData(0.1, 10.53767036592073)]
    [InlineData(0.5, 20.0)]
    [InlineData(0.9, 37.95905414669421)]
    [InlineData(0.99, 64.00148015885924)]
    public void LogNormal(double probability, double quantile) =>
        AssertShare(Draw(new LogNormal(Math.Log(20), 0.5)), probability, quantile);

    /// <summary>
    /// The shapes include some below 1, which pile the draws up against 0 or 1, and some large ones, which make the
    /// distribution nearly normal.
    /// </summary>
    [Theory]
    [InlineData(2, 5, 0.01, 0.026763191142755053)]
    [InlineData(2, 5, 0.1, 0.09259525891312873)]
    [InlineData(2, 5, 0.5, 0.26444998329566005)]
    [InlineData(2, 5, 0.9, 0.5103163065514917)]
    [InlineData(2, 5, 0.99, 0.7056863283197075)]
    [InlineData(0.5, 3, 0.01, 2.8445523288735243e-05)]
    [InlineData(0.5, 3, 0.1, 0.0028552950848807716)]
    [InlineData(0.5, 3, 0.5, 0.07903276707617297)]
    [InlineData(0.5, 3, 0.9, 0.38624888180536926)]
    [InlineData(0.5, 3, 0.99, 0.6961259482039219)]
    [InlineData(30, 0.2, 0.01, 0.9283072014132792)]
    [InlineData(30, 0.2, 0.1, 0.9797728829099026)]
    [InlineData(30, 0.2, 0.5, 0.9992993882498181)]
    [InlineData(30, 0.2, 0.9, 0.9999997795534541)]
    [InlineData(30, 0.2, 0.99, 0.9999999999977955)]
    [InlineData(1, 1, 0.01, 0.01)]
    [InlineData(1, 1, 0.5, 0.5)]
    [InlineData(1, 1, 0.99, 0.99)]
    [InlineData(400, 600, 0.01, 0.3642943497663918)]
    [InlineData(400, 600, 0.5, 0.39993330733513144)]
    [InlineData(400, 600, 0.99, 0.43629360633207304)]
    [InlineData(0.05, 0.02, 0.01, 7.375050354397961e-30)]
    [InlineData(0.05, 0.02, 0.1, 7.375050349321393e-10)]
    [InlineData(0.05, 0.02, 0.2, 0.0007727723051485245)]
    [InlineData(0.05, 0.02, 0.3, 0.7439651409926966)]
    [InlineData(0.05, 0.02, 0.5, 0.999999983369234)]
    public void Beta(double alpha, double beta, double probability, double quantile)
    {
        var draws = Draw(new Beta(alpha, beta));

        Assert.All(draws, static draw => Assert.InRange(draw, 0, 1));
        AssertShare(draws, probability, quantile);
    }

    /// <summary>
    /// The logarithm of a gamma number, against the logarithm of SciPy's quantile. For a shape of 0.001 the lowest
    /// quantiles are too small for SciPy to hold. Those two come from the start of the distribution's series, which
    /// gives the share below a small x as x^shape / Γ(shape + 1).
    /// </summary>
    [Theory]
    [InlineData(0.001, 0.01, -4605.7465795863745)]
    [InlineData(0.001, 0.1, -2303.1614865923284)]
    [InlineData(0.001, 0.5, -693.7235741582292)]
    [InlineData(0.001, 0.9, -105.93690925610944)]
    [InlineData(0.001, 0.99, -10.62670521673839)]
    [InlineData(0.3, 0.01, -15.711149869430919)]
    [InlineData(0.3, 0.1, -8.03561733621321)]
    [InlineData(0.3, 0.5, -2.615501067658653)]
    [InlineData(0.3, 0.9, -0.12238147224813499)]
    [InlineData(0.3, 0.99, 0.970555087970391)]
    [InlineData(1, 0.01, -4.600149226776581)]
    [InlineData(1, 0.1, -2.2503673273124445)]
    [InlineData(1, 0.5, -0.366512920581664)]
    [InlineData(1, 0.9, 0.834032445247956)]
    [InlineData(1, 0.99, 1.527179625807901)]
    [InlineData(2.5, 0.01, -1.2831998728530352)]
    [InlineData(2.5, 0.1, -0.2167217236084783)]
    [InlineData(2.5, 0.5, 0.7773642843279395)]
    [InlineData(2.5, 0.9, 1.5300003524313937)]
    [InlineData(2.5, 0.99, 2.0206380417841596)]
    [InlineData(100, 0.01, 4.359474013544298)]
    [InlineData(100, 0.1, 4.470697052917703)]
    [InlineData(100, 0.5, 4.6018332738776095)]
    [InlineData(100, 0.9, 4.72748094587892)]
    [InlineData(100, 0.99, 4.826091762469352)]
    public void LogGamma(double shape, double probability, double logQuantile)
    {
        var random = new RandomSource(seed: 1, stream: 0);
        double[] draws = [.. Enumerable.Range(0, Draws).Select(_ => random.NextLogGamma(shape))];

        Assert.All(draws, static draw => Assert.True(double.IsFinite(draw)));
        AssertShare(draws, probability, logQuantile);
    }

    [Fact]
    public void Each_element_uses_its_own_parameters()
    {
        var draws = Draw(new Normal(new double[] { 0, 100, -100 }, new double[] { 1, 0.001, 0.001 }), count: 3);

        Assert.InRange(draws[0], -6, 6);
        Assert.InRange(draws[1], 99.99, 100.01);
        Assert.InRange(draws[2], -100.01, -99.99);
    }

    [Fact]
    public void Draws_stay_within_what_the_distribution_allows()
    {
        Assert.All(Draw(new HalfNormal(3)), static draw => Assert.True(draw >= 0));
        Assert.All(Draw(new LogNormal(0, 2)), static draw => Assert.True(draw > 0));
    }

    /// <summary>A model would otherwise carry on with a number that means nothing.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Parameters_a_distribution_does_not_allow_give_NaN(double invalid)
    {
        Assert.Equal(double.NaN, Draw(new Normal(0, invalid), count: 1)[0]);
        Assert.Equal(double.NaN, Draw(new HalfNormal(invalid), count: 1)[0]);
        Assert.Equal(double.NaN, Draw(new LogNormal(0, invalid), count: 1)[0]);
        Assert.Equal(double.NaN, Draw(new Beta(invalid, 1), count: 1)[0]);
        Assert.Equal(double.NaN, Draw(new Beta(1, invalid), count: 1)[0]);
        Assert.Equal(double.NaN, new RandomSource(1, 0).NextLogGamma(invalid));
    }

    [Fact]
    public void A_log_normal_draw_cannot_be_zero()
    {
        Assert.Equal(double.NaN, Draw(new LogNormal(double.NegativeInfinity, 1), count: 1)[0]);
        Assert.Equal(double.NaN, Draw(new LogNormal(-1000, 1), count: 1)[0]);
    }

    [Fact]
    public void A_distribution_that_cannot_be_drawn_from_says_so()
    {
        var message = Assert.Throws<NotSupportedException>(() => new Binomial(10, 0.5).Parameters).Message;

        Assert.Contains("Binomial", message, StringComparison.Ordinal);
    }

    private static double[] Draw(Distribution distribution, int count = Draws)
    {
        var parameters = new GraphEvaluator(distribution.Parameters);
        parameters.Forward([]);
        var draws = new double[count];
        distribution.Draw(new RandomSource(seed: 1, stream: 0), parameters, draws);
        return draws;
    }

    private static void AssertShare(double[] draws, double probability, double quantile)
    {
        var share = draws.Count(draw => draw <= quantile) / (double)draws.Length;
        var standardError = Math.Sqrt(probability * (1 - probability) / draws.Length);

        Assert.Equal(probability, share, Tolerance * standardError);
    }
}
