using System.Numerics.Tensors;

namespace NetMC;

// Each operation states its value and its derivative. Everything else in a model, including every distribution,
// is built from these, so correct derivatives here give correct gradients everywhere.

/// <summary>
/// A model's free parameters: a slice of the position. NUTS holds them on the unconstrained scale. An update draws them
/// from their priors, and holds the values themselves.
/// </summary>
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

/// <summary>
/// A value that an earlier fit estimated: a slice of the numbers taken from one of its draws. It changes from draw to
/// draw, but nothing is estimated through it, so it has no gradient.
/// </summary>
internal sealed class FittedExpr(int offset, int length) : Expr(length)
{
    public int Offset => offset;

    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        // The evaluator copies the fitted values in.
    }

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        // A fitted value has no inputs to pass a gradient to.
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

internal class MultiplyExpr(Expr left, Expr right) : Expr(Functions.BroadcastLength(left, right), left, right)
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

    public ReadOnlySpan<int> Indices => _indices;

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

internal sealed class DotExpr : Expr
{
    private readonly Matrix _matrix;

    public DotExpr(Matrix matrix, Expr vector)
        : base(matrix?.Rows ?? throw new ArgumentNullException(nameof(matrix)), vector)
    {
        if (vector.Length != matrix.Columns)
        {
            throw new ArgumentException(
                $"A matrix with {matrix.Columns} columns cannot multiply a vector of length {vector.Length}.",
                nameof(vector));
        }

        _matrix = matrix;
    }

    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        for (var row = 0; row < output.Length; row++)
        {
            output[row] = TensorPrimitives.Dot(_matrix.Row(row), inputs[0]);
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

        for (var row = 0; row < outputGradient.Length; row++)
        {
            TensorPrimitives.MultiplyAdd(_matrix.Row(row), outputGradient[row], gradient, gradient);
        }
    }
}

/// <summary>A function applied to each element separately.</summary>
internal abstract class ElementwiseExpr(Expr x) : Expr(x.Length, x)
{
    private const int BlockLength = 256;

    /// <summary>Calculates the derivative at each x, given the value y already calculated there.</summary>
    private protected abstract void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result);

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        // A block at a time, so that the derivatives need only a small buffer on the stack.
        Span<double> buffer = stackalloc double[Math.Min(BlockLength, output.Length)];
        ReadOnlySpan<double> x = inputs[0];
        Span<double> gradient = inputGradients[0];

        for (var start = 0; start < gradient.Length; start += BlockLength)
        {
            var length = Math.Min(BlockLength, gradient.Length - start);
            var derivative = buffer[..length];
            var target = gradient.Slice(start, length);
            Derivative(x.Slice(start, length), output.Slice(start, length), derivative);
            TensorPrimitives.MultiplyAdd(outputGradient.Slice(start, length), derivative, target, target);
        }
    }
}

internal sealed class ReciprocalExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Reciprocal(inputs[0], output);

    private protected override void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result)
    {
        // -y²
        TensorPrimitives.Negate(y, result);
        TensorPrimitives.Multiply(result, y, result);
    }
}

internal sealed class ExpExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Exp(inputs[0], output);

    private protected override void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result) =>
        y.CopyTo(result);
}

internal sealed class LogExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Log(inputs[0], output);

    private protected override void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result) =>
        TensorPrimitives.Reciprocal(x, result);
}

internal sealed class LogOneMinusExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        SpecialFunctions.LogOneMinus(inputs[0], output);

    private protected override void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result)
    {
        // 1 / (x - 1)
        TensorPrimitives.Subtract(x, 1, result);
        TensorPrimitives.Reciprocal<double>(result, result);
    }
}

internal sealed class SigmoidExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        TensorPrimitives.Sigmoid(inputs[0], output);

    private protected override void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result)
    {
        // y (1 - y)
        TensorPrimitives.Subtract(1, y, result);
        TensorPrimitives.Multiply(result, y, result);
    }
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

    private protected override void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result)
    {
        // sigmoid(-x)
        TensorPrimitives.Negate(x, result);
        TensorPrimitives.Sigmoid<double>(result, result);
    }
}

internal sealed class LogGammaExpr(Expr x) : ElementwiseExpr(x)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        SpecialFunctions.LogGamma(inputs[0], output);

    private protected override void Derivative(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> result) =>
        SpecialFunctions.Digamma(x, result);
}

/// <summary>A function applied to each pair of elements from two expressions of the same length.</summary>
internal abstract class PairwiseExpr(Expr x, Expr n) : Expr(x.Length, x, n)
{
    private const int BlockLength = 256;

    /// <summary>Calculates the derivative with respect to each x.</summary>
    private protected abstract void DerivativeOfX(ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result);

    /// <summary>Calculates the derivative with respect to each n.</summary>
    private protected abstract void DerivativeOfN(ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result);

    internal override void Backward(
        ReadOnlySpan<double[]> inputs,
        ReadOnlySpan<double> output,
        ReadOnlySpan<double> outputGradient,
        ReadOnlySpan<double[]?> inputGradients)
    {
        Span<double> buffer = stackalloc double[Math.Min(BlockLength, output.Length)];

        for (var start = 0; start < output.Length; start += BlockLength)
        {
            var length = Math.Min(BlockLength, output.Length - start);
            var derivative = buffer[..length];
            var x = inputs[0].AsSpan(start, length);
            var n = inputs[1].AsSpan(start, length);

            if (inputGradients[0] is { } gradientOfX)
            {
                DerivativeOfX(x, n, derivative);
                ChainRule.Accumulate(gradientOfX.AsSpan(start, length), outputGradient.Slice(start, length), derivative);
            }

            if (inputGradients[1] is { } gradientOfN)
            {
                DerivativeOfN(x, n, derivative);
                ChainRule.Accumulate(gradientOfN.AsSpan(start, length), outputGradient.Slice(start, length), derivative);
            }
        }
    }
}

/// <summary>When the logarithm is known already, the log power is its product with the exponent.</summary>
internal sealed class LogPowerFromLogExpr(Expr log, Expr n) : MultiplyExpr(log, n)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        base.Forward(inputs, output);

        if (!output.Contains(double.NaN))
        {
            return;
        }

        // A zero base has log -infinity. Replace only the NaN from raising it to the power zero.
        for (var i = 0; i < output.Length; i++)
        {
            if (double.IsNegativeInfinity(Functions.Element(inputs[0], i)) && Functions.Element(inputs[1], i) == 0)
            {
                output[i] = 0;
            }
        }
    }
}

internal sealed class LogPowerExpr(Expr x, Expr n, bool complement) : PairwiseExpr(x, n)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output)
    {
        LogBase(inputs[0], output);
        TensorPrimitives.Multiply(output, inputs[1], output);
        ClearZeroPowers(inputs[0], inputs[1], output);
    }

    private protected override void DerivativeOfX(
        ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result)
    {
        if (complement)
        {
            TensorPrimitives.Subtract(x, 1, result);
            TensorPrimitives.Divide(n, result, result);
        }
        else
        {
            TensorPrimitives.Divide(n, x, result);
        }

        ClearZeroPowers(x, n, result);
    }

    private protected override void DerivativeOfN(
        ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result) => LogBase(x, result);

    private void LogBase(ReadOnlySpan<double> x, Span<double> result)
    {
        if (complement)
        {
            SpecialFunctions.LogOneMinus(x, result);
        }
        else
        {
            TensorPrimitives.Log(x, result);
        }
    }

    /// <summary>Leaves a negative base alone, because its logarithm does not exist.</summary>
    private void ClearZeroPowers(ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result)
    {
        for (var i = 0; i < result.Length; i++)
        {
            if (n[i] == 0 && (complement ? x[i] <= 1 : x[i] >= 0))
            {
                result[i] = 0;
            }
        }
    }
}

internal sealed class LogRisingPowerExpr(Expr x, Expr n) : PairwiseExpr(x, n)
{
    internal override void Forward(ReadOnlySpan<double[]> inputs, Span<double> output) =>
        SpecialFunctions.LogRisingPower(inputs[0], inputs[1], output);

    private protected override void DerivativeOfX(
        ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result) =>
        SpecialFunctions.LogRisingPowerDerivative(x, n, result);

    private protected override void DerivativeOfN(
        ReadOnlySpan<double> x, ReadOnlySpan<double> n, Span<double> result)
    {
        TensorPrimitives.Add(x, n, result);
        SpecialFunctions.Digamma(result, result);
    }
}

internal static class ChainRule
{
    /// <summary>
    /// Adds <paramref name="outputGradient"/> times <paramref name="factor"/> to <paramref name="gradient"/>. An
    /// input that was broadcast affected every element of the output, so its contributions are summed.
    /// </summary>
    public static void Accumulate(
        Span<double> gradient, ReadOnlySpan<double> outputGradient, ReadOnlySpan<double> factor)
    {
        if (gradient.IsEmpty)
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
