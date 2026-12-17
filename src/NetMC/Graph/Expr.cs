using System.Collections.Immutable;

namespace NetMC;

/// <summary>
/// A scalar or vector quantity in a model: a constant, a parameter, or something calculated from them.
/// </summary>
/// <remarks>
/// Arithmetic on expressions records a graph instead of calculating a number. The sampler evaluates that graph
/// forwards for the log density and backwards for its gradient. An expression of length 1 broadcasts against any
/// other length.
/// </remarks>
public abstract class Expr
{
    private protected Expr(int length, params ReadOnlySpan<Expr> inputs)
    {
        Length = length;
        Inputs = [.. inputs];

        foreach (var input in inputs)
        {
            DependsOnParameters |= input.DependsOnParameters;
        }
    }

    /// <summary>The number of elements. A scalar has one.</summary>
    public int Length { get; }

    internal ImmutableArray<Expr> Inputs { get; }

    /// <summary>Whether the value can change during sampling, and so needs a gradient.</summary>
    internal bool DependsOnParameters { get; private protected init; }

    /// <summary>One element, as a scalar.</summary>
    public Expr this[int index] => Functions.Gather(this, [index]);

    /// <summary>
    /// The elements at <paramref name="indices"/>, which can repeat. Use it to give each observation the value of
    /// its group: <c>effect[groupOfObservation]</c>.
    /// </summary>
    public Expr this[ReadOnlySpan<int> indices] => Functions.Gather(this, indices);

    /// <summary>Makes a constant from a number.</summary>
    public static implicit operator Expr(double value) => new Constant(value);

    /// <summary>Makes a constant from a copy of an array.</summary>
    public static implicit operator Expr(double[] values) => new Constant(values);

    /// <summary>Makes a constant from whole numbers.</summary>
    public static implicit operator Expr(int[] values) => new Constant(values);

    /// <summary>Adds each pair of elements.</summary>
    public static Expr operator +(Expr left, Expr right) => Functions.Add(left, right);

    /// <summary>Subtracts each pair of elements.</summary>
    public static Expr operator -(Expr left, Expr right) => Functions.Add(left, Functions.Multiply(-1, right));

    /// <summary>Changes the sign of each element.</summary>
    public static Expr operator -(Expr value) => Functions.Multiply(-1, value);

    /// <summary>Multiplies each pair of elements. This is not a matrix product.</summary>
    public static Expr operator *(Expr left, Expr right) => Functions.Multiply(left, right);

    /// <summary>Divides each pair of elements.</summary>
    public static Expr operator /(Expr left, Expr right) => Functions.Multiply(left, Functions.Reciprocal(right));

    /// <summary>Calculates the value from the values of <see cref="Inputs"/>.</summary>
    internal abstract void Forward(ReadOnlySpan<double[]> inputs, Span<double> output);

    /// <summary>
    /// Applies the chain rule: adds this expression's contribution to the gradient of each input. An input's
    /// entry is null when it does not depend on a parameter.
    /// </summary>
    internal abstract void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients);
}
