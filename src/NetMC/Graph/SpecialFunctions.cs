namespace NetMC;

/// <summary>Functions that .NET does not supply, or supplies without enough accuracy.</summary>
internal static class SpecialFunctions
{
    private const double HalfLogTwoPi = 0.91893853320467274178;

    /// <summary>From here up, the truncated series below are accurate to about double precision.</summary>
    private const double SeriesFrom = 10;

    /// <summary>
    /// log(1 + x), accurate when x is small. Adding a small x to 1 loses digits. The factor x / ((1 + x) - 1) puts
    /// back what the addition lost.
    /// </summary>
    public static double LogOnePlus(double x)
    {
        var sum = 1 + x;

        if (sum == 1)
        {
            return x;
        }

        return double.IsPositiveInfinity(sum) ? sum : Math.Log(sum) * (x / (sum - 1));
    }

    /// <summary>The logarithm of the gamma function for x &gt; 0.</summary>
    /// <remarks>Stirling's series, after log Γ(x) = log Γ(x + 1) - log x has moved x up to where it is accurate.</remarks>
    public static double LogGamma(double x)
    {
        if (double.IsNaN(x) || x < 0)
        {
            return double.NaN;
        }

        if (x == 0 || double.IsPositiveInfinity(x))
        {
            return double.PositiveInfinity;
        }

        var product = 1.0;

        while (x < SeriesFrom)
        {
            product *= x;
            x++;
        }

        var r = 1 / x;
        var r2 = r * r;
        var series = -691.0 / 360360;
        series = (series * r2) + (1.0 / 1188);
        series = (series * r2) - (1.0 / 1680);
        series = (series * r2) + (1.0 / 1260);
        series = (series * r2) - (1.0 / 360);
        series = (series * r2) + (1.0 / 12);

        return ((x - 0.5) * Math.Log(x)) - x + HalfLogTwoPi + (series * r) - Math.Log(product);
    }

    /// <summary>The derivative of <see cref="LogGamma"/> for x &gt; 0, by the same method.</summary>
    public static double Digamma(double x)
    {
        if (double.IsNaN(x) || x <= 0)
        {
            return double.NaN;
        }

        var shift = 0.0;

        while (x < SeriesFrom)
        {
            shift += 1 / x;
            x++;
        }

        var r2 = 1 / (x * x);
        var series = -691.0 / 32760;
        series = (series * r2) + (1.0 / 132);
        series = (series * r2) - (1.0 / 240);
        series = (series * r2) + (1.0 / 252);
        series = (series * r2) - (1.0 / 120);
        series = (series * r2) + (1.0 / 12);

        return Math.Log(x) - (0.5 / x) - (series * r2) - shift;
    }
}
