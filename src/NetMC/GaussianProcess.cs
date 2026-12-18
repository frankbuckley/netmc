using static NetMC.Functions;

namespace NetMC;

/// <summary>
/// The geometry of a Hilbert space approximation to a Gaussian process (HSGP) over one input, such as age.
/// </summary>
/// <remarks>
/// <para>
/// A Gaussian process is a prior over smooth curves. Used exactly, it needs the covariance of every pair of
/// observations, and its cost grows with the cube of their number. The approximation writes the curve as a weighted sum
/// of sine waves that are zero at both ends of an interval. The waves never change, so only their weights are sampled.
/// </para>
/// <para>
/// The kernel is the squared exponential: values a distance d apart have covariance
/// amplitude² exp(-d² / (2 lengthScale²)). See Riutort-Mayol and others (2022), https://arxiv.org/abs/2004.11408.
/// </para>
/// </remarks>
public sealed class Hsgp
{
    private readonly double[] _frequencies;

    /// <summary>Uses sine waves that are zero at <paramref name="centre"/> ± <paramref name="halfWidth"/>.</summary>
    /// <param name="centre">The middle of the interval.</param>
    /// <param name="halfWidth">
    /// The distance from the middle to each end. It must go well beyond the data, because the curve is forced to zero at
    /// the ends.
    /// </param>
    /// <param name="waves">The number of sine waves. Shorter length scales need more.</param>
    public Hsgp(double centre, double halfWidth, int waves)
    {
        if (!double.IsFinite(centre))
        {
            throw new ArgumentOutOfRangeException(nameof(centre), centre, "Must be finite.");
        }

        if (!(halfWidth > 0) || !double.IsFinite(halfWidth))
        {
            throw new ArgumentOutOfRangeException(nameof(halfWidth), halfWidth, "Must be positive and finite.");
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(waves, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(waves, Array.MaxLength);
        if (!double.IsFinite(waves * (Math.PI / 2) / halfWidth))
        {
            throw new ArgumentOutOfRangeException(nameof(halfWidth), halfWidth, "The wave frequencies must be finite.");
        }

        (Centre, HalfWidth) = (centre, halfWidth);
        _frequencies = [.. Enumerable.Range(1, waves).Select(j => j * (Math.PI / 2) / halfWidth)];
    }

    /// <summary>The middle of the interval.</summary>
    public double Centre { get; }

    /// <summary>The distance from the middle of the interval to each end.</summary>
    public double HalfWidth { get; }

    /// <summary>The number of sine waves.</summary>
    public int Waves => _frequencies.Length;

    /// <summary>Chooses an interval and number of waves by the rule of thumb in section 4.3 of the paper.</summary>
    /// <param name="from">The lowest input at which the curve will be used, for predictions as well as data.</param>
    /// <param name="to">The highest input at which the curve will be used.</param>
    /// <param name="shortest">The shortest length scale the prior makes likely.</param>
    /// <param name="longest">The longest length scale the prior makes likely.</param>
    public static Hsgp ForDomain(double from, double to, double shortest, double longest)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(from, to);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(shortest);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(shortest, longest);

        // Halve before adding or subtracting so that a finite midpoint and range stay finite.
        var halfRange = (to / 2) - (from / 2);
        var halfWidth = Math.Max(1.2 * halfRange, 3.2 * longest);
        var waves = Math.Ceiling(1.75 * (halfWidth / shortest));

        if (double.IsFinite(halfWidth) && waves > Array.MaxLength)
        {
            throw new ArgumentOutOfRangeException(
                nameof(shortest), shortest, $"Too short for this domain: it would need {waves:G3} waves.");
        }

        return new Hsgp((from / 2) + (to / 2), halfWidth, (int)waves);
    }

    /// <summary>The height of each wave at each input: a row for each input and a column for each wave.</summary>
    internal Matrix WavesAt(ReadOnlySpan<double> inputs)
    {
        ArgumentOutOfRangeException.ThrowIfZero(inputs.Length, nameof(inputs));
        var heights = new Matrix(inputs.Length, Waves);
        var scale = 1 / Math.Sqrt(HalfWidth);

        // Rounding can put an input at one of the ends just outside.
        const double Furthest = 1 + 1e-9;

        for (var i = 0; i < inputs.Length; i++)
        {
            var fraction = (inputs[i] - Centre) / HalfWidth;

            if (!(Math.Abs(fraction) <= Furthest))
            {
                throw new ArgumentOutOfRangeException(
                    nameof(inputs),
                    inputs[i],
                    $"The approximation covers only {Centre - HalfWidth:G6} to {Centre + HalfWidth:G6}.");
            }

            if (Math.Abs(fraction) >= 1)
            {
                // Every sine wave is exactly zero at both ends.
                continue;
            }

            var angle = (fraction + 1) * (Math.PI / 2);
            var row = heights.MutableRow(i);

            for (var j = 0; j < row.Length; j++)
            {
                row[j] = scale * Math.Sin((j + 1) * angle);
            }
        }

        return heights;
    }

    /// <summary>The prior standard deviation of each wave's weight: the root of the kernel's spectral density.</summary>
    internal Expr WeightScales(Expr lengthScale, Expr amplitude) =>
        amplitude * Exp((0.25 * Math.Log(2 * Math.PI)) + (0.5 * Log(lengthScale)) - (0.25 * Square(lengthScale * _frequencies)));
}

/// <summary>An unknown smooth curve with a Gaussian process prior. Create one with <see cref="Model.GaussianProcess"/>.</summary>
public sealed class GaussianProcess
{
    private readonly Hsgp _approximation;
    private readonly Expr _weights;

    internal GaussianProcess(Hsgp approximation, Expr weights) => (_approximation, _weights) = (approximation, weights);

    /// <summary>
    /// The height of the curve at each input. Call it again for other inputs of the same curve, such as ages to predict.
    /// </summary>
    /// <remarks>Repeated inputs can share work in one call. The result keeps their order and repetitions.</remarks>
    public Expr At(params ReadOnlySpan<double> inputs) => At(inputs, transform: null);

    /// <summary>Combines each input and its height, then returns the results in observation order.</summary>
    /// <param name="inputs">The inputs in observation order.</param>
    /// <param name="transform">
    /// Called once when building the model, with the distinct inputs in order of first appearance and their heights.
    /// Return one value per distinct input, as in <c>(age, h) => Sigmoid(intercept + slope * age + h)</c>.
    /// Pass null for the heights themselves. Apply observation-specific effects to the returned expression.
    /// </param>
    public Expr At(ReadOnlySpan<double> inputs, Func<Expr, Expr, Expr>? transform)
    {
        // Prediction grids are often strictly increasing, so we can skip building the index.
        if (StrictlyIncreasing(inputs))
        {
            return ValuesAt(inputs);
        }

        var rowOf = new Dictionary<double, int>();
        foreach (var input in inputs)
        {
            rowOf.TryAdd(input, rowOf.Count);

            // Indexing costs a pass over every input in each direction. For heights alone, keep
            // the direct product if fewer than a quarter of its rows would be saved.
            if (transform is null && rowOf.Count > 0.75 * inputs.Length)
            {
                return ValuesAt(inputs);
            }
        }

        if (rowOf.Count == inputs.Length)
        {
            return ValuesAt(inputs);
        }

        var distinct = new double[rowOf.Count];
        foreach (var (input, row) in rowOf)
        {
            distinct[row] = input;
        }

        var rows = new int[inputs.Length];
        for (var i = 0; i < inputs.Length; i++)
        {
            rows[i] = rowOf[inputs[i]];
        }

        // Indexing restores the input order and adds each observation's gradient to its row.
        return ValuesAt(distinct)[rows];

        Expr ValuesAt(ReadOnlySpan<double> at)
        {
            var heights = Dot(_approximation.WavesAt(at), _weights);
            if (transform is null)
            {
                return heights;
            }

            var result = transform(new Constant(at), heights);
            if (result is null || result.Length != at.Length)
            {
                throw new ArgumentException("Return one value per distinct input.", nameof(transform));
            }

            return result;
        }
    }

    private static bool StrictlyIncreasing(ReadOnlySpan<double> inputs)
    {
        for (var i = 1; i < inputs.Length; i++)
        {
            if (!(inputs[i] > inputs[i - 1]))
            {
                return false;
            }
        }

        return true;
    }
}
