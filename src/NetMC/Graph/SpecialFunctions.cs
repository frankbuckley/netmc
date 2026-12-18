using System.Numerics;

namespace NetMC;

/// <summary>Functions that .NET does not supply, or supplies without enough accuracy.</summary>
internal static class SpecialFunctions
{
    /// <summary>From here up, the truncated series below are accurate to about double precision.</summary>
    private const int SeriesFrom = 10;

    private static readonly Vector<double> s_seriesFrom = new(SeriesFrom);

    /// <summary>From here up, log Γ(x + n) - log Γ(x) is rearranged. Below, subtracting loses only about 1e-12.</summary>
    internal const int RearrangeFrom = 1000;

    private static readonly Vector<double> s_rearrangeFrom = new(RearrangeFrom);

    private static readonly Vector<double> s_half = new(0.5);
    private static readonly Vector<double> s_halfLogTwoPi = new(0.91893853320467274178);
    private static readonly Vector<double> s_infinity = new(double.PositiveInfinity);
    private static readonly Vector<double> s_nan = new(double.NaN);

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

    /// <summary>
    /// exp(x) - 1, accurate when x is small. Subtracting 1 from exp(x) loses digits. The factor x / log(exp(x)) puts
    /// back what rounding exp(x) lost. See Higham (2002), "Accuracy and Stability of Numerical Algorithms", 1.14.1.
    /// </summary>
    public static double ExpMinusOne(double x)
    {
        var power = Math.Exp(x);

        if (power == 1)
        {
            return x;
        }

        var difference = power - 1;
        return difference == -1 || double.IsPositiveInfinity(power) ? difference : difference * (x / Math.Log(power));
    }

    /// <summary>log(1 - x) for each x, accurate even when 1 - x rounds to 1.</summary>
    public static void LogOneMinus(ReadOnlySpan<double> x, Span<double> result)
    {
        for (var i = 0; i < x.Length; i++)
        {
            result[i] = LogOnePlus(-x[i]);
        }
    }

    /// <summary>The logarithm of the gamma function for each x &gt; 0.</summary>
    public static void LogGamma(ReadOnlySpan<double> x, Span<double> result) => Apply<LogGammaFunction>(x, result);

    /// <summary>The derivative of <see cref="LogGamma"/> for each x &gt; 0.</summary>
    public static void Digamma(ReadOnlySpan<double> x, Span<double> result) => Apply<DigammaFunction>(x, result);

    /// <summary>log Γ(x + n) - log Γ(x) for each pair of x and n from 0, accurate even when x is huge.</summary>
    public static void LogRisingPower(ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result) =>
        Apply<LogRisingPowerFunction>(x, n, result);

    /// <summary>The derivative of <see cref="LogRisingPower"/> with respect to each x.</summary>
    public static void LogRisingPowerDerivative(ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result) =>
        Apply<LogRisingPowerDerivativeFunction>(x, n, result);

    /// <summary>Applies a function to as many elements at once as the processor can.</summary>
    private static void Apply<TFunction>(ReadOnlySpan<double> x, Span<double> result)
        where TFunction : struct, IVectorFunction
    {
        var width = Vector<double>.Count;
        var i = 0;

        for (; i <= x.Length - width; i += width)
        {
            TFunction.Invoke(new Vector<double>(x[i..])).CopyTo(result[i..]);
        }

        if (i < x.Length)
        {
            Span<double> last = stackalloc double[width];
            x[i..].CopyTo(last);
            TFunction.Invoke(new Vector<double>(last)).CopyTo(last);
            last[..(x.Length - i)].CopyTo(result[i..]);
        }
    }

    /// <summary>Applies a function to as many pairs of elements at once as the processor can.</summary>
    private static void Apply<TFunction>(ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result)
        where TFunction : struct, IPairwiseVectorFunction
    {
        var width = Vector<double>.Count;
        var i = 0;

        for (; i <= x.Length - width; i += width)
        {
            TFunction.Invoke(new Vector<double>(x[i..]), new Vector<double>(n[i..])).CopyTo(result[i..]);
        }

        if (i < x.Length)
        {
            Span<double> lastX = stackalloc double[width];
            Span<double> lastN = stackalloc double[width];
            x[i..].CopyTo(lastX);
            n[i..].CopyTo(lastN);
            TFunction.Invoke(new Vector<double>(lastX), new Vector<double>(lastN)).CopyTo(lastX);
            lastX[..(x.Length - i)].CopyTo(result[i..]);
        }
    }

    /// <summary>The same as the scalar <see cref="LogOnePlus(double)"/>, for x &gt;= 0.</summary>
    private static Vector<double> LogOnePlus(Vector<double> x)
    {
        var sum = Vector<double>.One + x;
        var log = Vector.Log(sum) * (x / (sum - Vector<double>.One));
        return Vector.ConditionalSelect(Vector.Equals(sum, Vector<double>.One), x, log);
    }

    /// <summary>The part of Stirling's series for log Γ(x) that shrinks as x grows.</summary>
    private static Vector<double> LogGammaSeries(Vector<double> x)
    {
        var r = Vector<double>.One / x;
        return r * Polynomial(r * r, -691.0 / 360360, 1.0 / 1188, -1.0 / 1680, 1.0 / 1260, -1.0 / 360, 1.0 / 12);
    }

    /// <summary>The derivative of <see cref="LogGammaSeries"/>, with its sign changed.</summary>
    private static Vector<double> DigammaSeries(Vector<double> x)
    {
        var r = Vector<double>.One / x;
        var r2 = r * r;
        return r2 * Polynomial(r2, -691.0 / 32760, 1.0 / 132, -1.0 / 240, 1.0 / 252, -1.0 / 120, 1.0 / 12);
    }

    /// <summary>Evaluates a polynomial in x, given its coefficients from the highest power down.</summary>
    private static Vector<double> Polynomial(Vector<double> x, params ReadOnlySpan<double> coefficients)
    {
        var sum = Vector<double>.Zero;

        foreach (var coefficient in coefficients)
        {
            sum = (sum * x) + new Vector<double>(coefficient);
        }

        return sum;
    }

    private interface IVectorFunction
    {
        static abstract Vector<double> Invoke(Vector<double> x);
    }

    private interface IPairwiseVectorFunction
    {
        static abstract Vector<double> Invoke(Vector<double> x, Vector<double> n);
    }

    /// <summary>
    /// Stirling's series, which is accurate for large x. Below that, Γ(x) = Γ(x + 10) / (x (x + 1) ... (x + 9)).
    /// </summary>
    private readonly struct LogGammaFunction : IVectorFunction
    {
        public static Vector<double> Invoke(Vector<double> x)
        {
            var shifted = x;
            var correction = Vector<double>.Zero;

            if (Vector.LessThanAny(x, s_seriesFrom))
            {
                var isSmall = Vector.LessThan(x, s_seriesFrom);
                var product = x;

                for (var k = 1; k < SeriesFrom; k++)
                {
                    product *= x + new Vector<double>(k);
                }

                shifted = Vector.ConditionalSelect(isSmall, x + s_seriesFrom, x);
                correction = Vector.ConditionalSelect(isSmall, Vector.Log(product), Vector<double>.Zero);
            }

            var result = ((shifted - s_half) * Vector.Log(shifted)) - shifted + s_halfLogTwoPi
                + LogGammaSeries(shifted) - correction;

            result = Vector.ConditionalSelect(Vector.Equals(x, s_infinity), s_infinity, result);
            return Vector.ConditionalSelect(Vector.LessThan(x, Vector<double>.Zero), s_nan, result);
        }
    }

    /// <summary>The derivative of the same series and product.</summary>
    private readonly struct DigammaFunction : IVectorFunction
    {
        public static Vector<double> Invoke(Vector<double> x)
        {
            var shifted = x;
            var correction = Vector<double>.Zero;

            if (Vector.LessThanAny(x, s_seriesFrom))
            {
                var isSmall = Vector.LessThan(x, s_seriesFrom);
                var product = x;
                var derivative = Vector<double>.One;

                for (var k = 1; k < SeriesFrom; k++)
                {
                    var factor = x + new Vector<double>(k);
                    derivative = (derivative * factor) + product;
                    product *= factor;
                }

                shifted = Vector.ConditionalSelect(isSmall, x + s_seriesFrom, x);
                correction = Vector.ConditionalSelect(isSmall, derivative / product, Vector<double>.Zero);
            }

            var result = Vector.Log(shifted) - (s_half / shifted) - DigammaSeries(shifted) - correction;
            return Vector.ConditionalSelect(Vector.GreaterThan(x, Vector<double>.Zero), result, s_nan);
        }
    }

    /// <summary>
    /// Subtracts the two logarithms unless x is large. Then it uses Stirling's series for both, rearranged so that their
    /// large parts cancel in the algebra and leave no rounding error.
    /// </summary>
    private readonly struct LogRisingPowerFunction : IPairwiseVectorFunction
    {
        public static Vector<double> Invoke(Vector<double> x, Vector<double> n)
        {
            var end = x + n;
            var result = LogGammaFunction.Invoke(end) - LogGammaFunction.Invoke(x);

            if (Vector.GreaterThanOrEqualAny(x, s_rearrangeFrom))
            {
                var rearranged = ((x - s_half) * LogOnePlus(n / x)) + (n * Vector.Log(end)) - n
                    + LogGammaSeries(end) - LogGammaSeries(x);
                result = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(x, s_rearrangeFrom), rearranged, result);
            }

            return Vector.ConditionalSelect(IsZeroPower(x, n), Vector<double>.Zero, result);
        }

        /// <summary>Any x to the power 0 is 1, even 0, but a negative x is not allowed.</summary>
        public static Vector<long> IsZeroPower(Vector<double> x, Vector<double> n) =>
            Vector.Equals(n, Vector<double>.Zero) & Vector.GreaterThanOrEqual(x, Vector<double>.Zero);
    }

    /// <summary>The derivative with respect to x, in the same two ways.</summary>
    private readonly struct LogRisingPowerDerivativeFunction : IPairwiseVectorFunction
    {
        public static Vector<double> Invoke(Vector<double> x, Vector<double> n)
        {
            var end = x + n;
            var result = DigammaFunction.Invoke(end) - DigammaFunction.Invoke(x);

            if (Vector.GreaterThanOrEqualAny(x, s_rearrangeFrom))
            {
                var ratio = n / x;
                var rearranged = LogOnePlus(ratio) + (s_half * ratio / end) - DigammaSeries(end) + DigammaSeries(x);
                result = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(x, s_rearrangeFrom), rearranged, result);
            }

            return Vector.ConditionalSelect(
                LogRisingPowerFunction.IsZeroPower(x, n), Vector<double>.Zero, result);
        }
    }
}
