namespace NetMC;

/// <summary>Fixed numbers in a model, such as observed data or the parameters of a prior.</summary>
public sealed class Constant : Expr
{
    /// <summary>Creates a scalar.</summary>
    public Constant(double value)
        : this([value])
    {
    }

    /// <summary>Creates a vector from a copy of <paramref name="values"/>.</summary>
    public Constant(ReadOnlySpan<double> values)
        : this(values.Length, nameof(values)) => values.CopyTo(Buffer);

    /// <summary>Creates a vector from whole numbers, such as counts.</summary>
    public Constant(ReadOnlySpan<int> values)
        : this(values.Length, nameof(values))
    {
        for (var i = 0; i < values.Length; i++)
        {
            Buffer[i] = values[i];
        }
    }

    private Constant(int length, string parameterName)
        : base(length)
    {
        ArgumentOutOfRangeException.ThrowIfZero(length, parameterName);
        Buffer = new double[length];
    }

    /// <summary>The numbers.</summary>
    public ReadOnlySpan<double> Values => Buffer;

    /// <summary>The array behind <see cref="Values"/>, which evaluators read in place. Nothing may write to it.</summary>
    internal double[] Buffer { get; }

    /// <summary>Makes a constant from a number.</summary>
    public static implicit operator Constant(double value) => new(value);

    /// <summary>Makes a constant from a copy of an array.</summary>
    public static implicit operator Constant(double[] values) => new(values);

    /// <summary>Makes a constant from whole numbers.</summary>
    public static implicit operator Constant(int[] values) => new(values);

    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) => Values.CopyTo(output);

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        // A constant has no inputs to pass a gradient to.
    }

    /// <summary>Evaluates a constant expression directly into its own buffer before sharing it.</summary>
    internal static Constant Evaluate(Expr expression, ReadOnlySpan<double[]> inputs)
    {
        var result = new Constant(expression.Length, nameof(expression));
        expression.Forward(inputs, result.Buffer);
        return result;
    }
}
