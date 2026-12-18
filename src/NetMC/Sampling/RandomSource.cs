using System.Numerics;
using System.Security.Cryptography;

namespace NetMC;

/// <summary>A repeatable stream of random bits for a given seed and stream number.</summary>
/// <remarks>
/// xoshiro256++ by Blackman and Vigna, https://prng.di.unimi.it. <see cref="Random"/> does not promise the same
/// sequence between versions. Floating-point functions such as Math.Log can still vary slightly across platforms.
/// </remarks>
internal sealed class RandomSource
{
    private ulong _s0;
    private ulong _s1;
    private ulong _s2;
    private ulong _s3;
    private double? _spareNormal;

    /// <summary>Creates one of many independent sequences for a seed.</summary>
    public RandomSource(ulong seed, ulong stream)
    {
        // SplitMix64 turns similar seeds and streams into unrelated states, as the authors recommend.
        var mixed = seed;
        mixed = SplitMix64(ref mixed) ^ stream;
        _s0 = SplitMix64(ref mixed);
        _s1 = SplitMix64(ref mixed);
        _s2 = SplitMix64(ref mixed);
        _s3 = SplitMix64(ref mixed);
    }

    /// <summary>Creates a generator with an exact state, to check against published output.</summary>
    internal RandomSource(ulong s0, ulong s1, ulong s2, ulong s3) => (_s0, _s1, _s2, _s3) = (s0, s1, s2, s3);

    public static ulong NewSeed()
    {
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        RandomNumberGenerator.Fill(bytes);
        return BitConverter.ToUInt64(bytes);
    }

    public ulong NextUInt64()
    {
        var result = BitOperations.RotateLeft(_s0 + _s3, 23) + _s0;
        var t = _s1 << 17;
        _s2 ^= _s0;
        _s3 ^= _s1;
        _s1 ^= _s2;
        _s0 ^= _s3;
        _s2 ^= t;
        _s3 = BitOperations.RotateLeft(_s3, 45);
        return result;
    }

    /// <summary>A number from 0 up to but not including 1.</summary>
    public double NextDouble() => (NextUInt64() >> 11) * (1.0 / (1UL << 53));

    /// <summary>A standard normal number, by Marsaglia's polar method, which makes them in pairs.</summary>
    public double NextNormal()
    {
        if (_spareNormal is { } spare)
        {
            _spareNormal = null;
            return spare;
        }

        while (true)
        {
            var x = (2 * NextDouble()) - 1;
            var y = (2 * NextDouble()) - 1;
            var square = (x * x) + (y * y);

            if (square is > 0 and < 1)
            {
                var scale = Math.Sqrt(-2 * Math.Log(square) / square);
                _spareNormal = y * scale;
                return x * scale;
            }
        }
    }

    /// <summary>The logarithm of a gamma-distributed number with a scale of 1.</summary>
    /// <remarks>
    /// Marsaglia and Tsang (2000), "A simple method for generating gamma variables",
    /// https://doi.org/10.1145/358407.358414. For a shape below 1, the paper multiplies a draw for shape + 1 by a uniform
    /// number to the power 1 / shape. A small shape makes that product round to zero, so this returns its logarithm.
    /// </remarks>
    public double NextLogGamma(double shape)
    {
        if (!(shape > 0) || double.IsPositiveInfinity(shape))
        {
            return double.NaN;
        }

        if (shape < 1)
        {
            // 1 - NextDouble() is above zero, so its logarithm is finite.
            return NextLogGamma(shape + 1) + (Math.Log(1 - NextDouble()) / shape);
        }

        var d = shape - (1.0 / 3);
        var c = 1 / Math.Sqrt(9 * d);

        while (true)
        {
            var x = NextNormal();
            var v = 1 + (c * x);

            if (v <= 0)
            {
                continue;
            }

            v = v * v * v;
            var u = 1 - NextDouble();
            var squared = x * x;

            // The first test accepts most draws without calculating a logarithm.
            if (u < 1 - (0.0331 * squared * squared) || Math.Log(u) < (0.5 * squared) + (d * (1 - v + Math.Log(v))))
            {
                return Math.Log(d * v);
            }
        }
    }

    private static ulong SplitMix64(ref ulong state)
    {
        state += 0x9E3779B97F4A7C15;
        var z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }
}
