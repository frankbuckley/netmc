using System.Numerics.Tensors;

namespace NetMC;

// Each operation states its value and its derivative. Everything else in a model, including every distribution,
// is built from these, so correct derivatives here give correct gradients everywhere.

/// <summary>A model's free parameters on the unconstrained scale: a slice of the sampler's position.</summary>
internal sealed class ParameterExpr : Expr
{
    public ParameterExpr(int offset, int length)
        : base(length)
    {
        Offset = offset;
        DependsOnParameters = true;
    }

    public int Offset { get; }

    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        // The evaluator copies the position in.
    }

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        // The evaluator copies the gradient out.
    }
}

internal sealed class AddExpr(Expr left, Expr right) : Expr(Functions.BroadcastLength(left, right), left, right)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        var (left, right) = (inputs[0], inputs[1]);

        if (left.Length == right.Length)
        {
            TensorPrimitives.Add(left, right, output);
        }
        else if (right.Length == 1)
        {
            TensorPrimitives.Add(left, right[0], output);
        }
        else
        {
            TensorPrimitives.Add(right, left[0], output);
        }
    }

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        ChainRule.Accumulate(inputGradients[0], outputGradient, [1.0]);
        ChainRule.Accumulate(inputGradients[1], outputGradient, [1.0]);
    }
}

internal sealed class MultiplyExpr(Expr left, Expr right) : Expr(Functions.BroadcastLength(left, right), left, right)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        var (left, right) = (inputs[0], inputs[1]);

        if (left.Length == right.Length)
        {
            TensorPrimitives.Multiply(left, right, output);
        }
        else if (right.Length == 1)
        {
            TensorPrimitives.Multiply(left, right[0], output);
        }
        else
        {
            TensorPrimitives.Multiply(right, left[0], output);
        }
    }

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        ChainRule.Accumulate(inputGradients[0], outputGradient, inputs[1]);
        ChainRule.Accumulate(inputGradients[1], outputGradient, inputs[0]);
    }
}

internal sealed class SumExpr(Expr x) : Expr(1, x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        output[0] = TensorPrimitives.Sum<double>(inputs[0]);

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        if (inputGradients[0] is { } gradient)
        {
            TensorPrimitives.Add(gradient, outputGradient[0], gradient);
        }
    }
}

internal sealed class GatherExpr : Expr
{
    private readonly int[] _indices;

    public GatherExpr(Expr source, ReadOnlySpan<int> indices)
        : base(indices.Length, source)
    {
        ArgumentOutOfRangeException.ThrowIfZero(indices.Length, nameof(indices));

        foreach (var index in indices)
        {
            if ((uint)index >= (uint)source.Length)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(indices), index, $"An index must be from 0 to {source.Length - 1}.");
            }
        }

        _indices = indices.ToArray();
    }

    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        var source = inputs[0];

        for (var i = 0; i < _indices.Length; i++)
        {
            output[i] = source[_indices[i]];
        }
    }

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        if (inputGradients[0] is not { } gradient)
        {
            return;
        }

        // An element used by several observations collects the gradient of each.
        for (var i = 0; i < _indices.Length; i++)
        {
            gradient[_indices[i]] += outputGradient[i];
        }
    }
}

/// <summary>A function applied to each element separately.</summary>
internal abstract class ElementwiseExpr(Expr x) : Expr(x.Length, x)
{
    /// <summary>The derivative at x, given the value y already calculated there.</summary>
    private protected abstract double Derivative(double x, double y);

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        if (inputGradients[0] is not { } gradient)
        {
            return;
        }

        var x = inputs[0];

        for (var i = 0; i < gradient.Length; i++)
        {
            gradient[i] += outputGradient[i] * Derivative(x[i], output[i]);
        }
    }
}

internal sealed class ReciprocalExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Reciprocal(inputs[0], output);

    private protected override double Derivative(double x, double y) => -y * y;
}

internal sealed class ExpExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Exp(inputs[0], output);

    private protected override double Derivative(double x, double y) => y;
}

internal sealed class LogExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Log(inputs[0], output);

    private protected override double Derivative(double x, double y) => 1 / x;
}

internal sealed class LogOneMinusExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        var x = inputs[0];

        for (var i = 0; i < x.Length; i++)
        {
            output[i] = SpecialFunctions.LogOnePlus(-x[i]);
        }
    }

    private protected override double Derivative(double x, double y) => -1 / (1 - x);
}

internal sealed class SigmoidExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Sigmoid(inputs[0], output);

    private protected override double Derivative(double x, double y) => y * (1 - y);
}

internal sealed class LogSigmoidExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        var x = inputs[0];

        // Both branches equal -log(1 + e^-x). Each keeps its exponential at or below 1.
        for (var i = 0; i < x.Length; i++)
        {
            output[i] = x[i] >= 0
                ? -SpecialFunctions.LogOnePlus(Math.Exp(-x[i]))
                : x[i] - SpecialFunctions.LogOnePlus(Math.Exp(x[i]));
        }
    }

    private protected override double Derivative(double x, double y) => 1 / (1 + Math.Exp(x));
}

internal sealed class LogGammaExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        var x = inputs[0];

        for (var i = 0; i < x.Length; i++)
        {
            output[i] = SpecialFunctions.LogGamma(x[i]);
        }
    }

    private protected override double Derivative(double x, double y) => SpecialFunctions.Digamma(x);
}

internal static class ChainRule
{
    /// <summary>
    /// Adds <paramref name="outputGradient"/> times <paramref name="factor"/> to <paramref name="gradient"/>. An
    /// input that was broadcast affected every element of the output, so its contributions are summed.
    /// </summary>
    public static void Accumulate(double[]? gradient, ReadOnlySpan<double> outputGradient, ReadOnlySpan<double> factor)
    {
        if (gradient is null)
        {
            return;
        }

        if (gradient.Length == outputGradient.Length)
        {
            if (factor.Length == 1)
            {
                TensorPrimitives.MultiplyAdd(outputGradient, factor[0], gradient, gradient);
            }
            else
            {
                TensorPrimitives.MultiplyAdd(outputGradient, factor, gradient, gradient);
            }
        }
        else
        {
            gradient[0] += factor.Length == 1
                ? TensorPrimitives.Sum(outputGradient) * factor[0]
                : TensorPrimitives.Dot(outputGradient, factor);
        }
    }
}
