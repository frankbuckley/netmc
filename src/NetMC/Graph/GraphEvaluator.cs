namespace NetMC;

/// <summary>Evaluates a set of expressions, and the gradient of the first, at a position in parameter space.</summary>
/// <remarks>
/// The buffers are allocated once and reused, so evaluation allocates nothing. They also make an evaluator unsafe to
/// share between threads: each chain has its own.
/// </remarks>
internal sealed class GraphEvaluator
{
    private readonly Expr[] _order;
    private readonly double[][] _values;
    private readonly double[]?[] _gradients;
    private readonly double[][][] _inputValues;
    private readonly double[]?[][] _inputGradients;
    private readonly int[] _outputs;

    public GraphEvaluator(params ReadOnlySpan<Expr> outputs)
    {
        _order = InputsFirst(outputs);
        _values = new double[_order.Length][];
        _gradients = new double[]?[_order.Length];
        _inputValues = new double[_order.Length][][];
        _inputGradients = new double[]?[_order.Length][];

        var slots = new Dictionary<Expr, int>(_order.Length, ReferenceEqualityComparer.Instance);

        for (var i = 0; i < _order.Length; i++)
        {
            var expression = _order[i];
            slots.Add(expression, i);
            _values[i] = expression is Constant constant ? constant.Buffer : new double[expression.Length];
            _gradients[i] = expression.DependsOnParameters ? new double[expression.Length] : null;
            _inputValues[i] = [.. expression.Inputs.Select(input => _values[slots[input]])];
            _inputGradients[i] = [.. expression.Inputs.Select(input => _gradients[slots[input]])];
        }

        _outputs = new int[outputs.Length];

        for (var i = 0; i < outputs.Length; i++)
        {
            _outputs[i] = slots[outputs[i]];
        }
    }

    /// <summary>The value of an output after <see cref="Forward(ReadOnlySpan{double})"/>.</summary>
    public ReadOnlySpan<double> Value(int output) => _values[_outputs[output]];

    /// <summary>Calculates every expression, inputs before the expressions that use them.</summary>
    public void Forward(ReadOnlySpan<double> position) => Forward(position, fitted: default);

    /// <summary>Calculates every expression for one draw of an earlier fit.</summary>
    /// <param name="position">The values of the parameters.</param>
    /// <param name="fitted">The values that each <see cref="FittedExpr"/> takes from the draw.</param>
    public void Forward(ReadOnlySpan<double> position, ReadOnlySpan<double> fitted)
    {
        for (var i = 0; i < _order.Length; i++)
        {
            switch (_order[i])
            {
                case Constant:
                    break;
                case ParameterExpr parameter:
                    position.Slice(parameter.Offset, parameter.Length).CopyTo(_values[i]);
                    break;
                case FittedExpr value:
                    fitted.Slice(value.Offset, value.Length).CopyTo(_values[i]);
                    break;
                default:
                    _order[i].Forward(_inputValues[i], _values[i]);
                    break;
            }
        }
    }

    /// <summary>
    /// Writes the gradient of the first output, which must be a scalar, with respect to the position. Call
    /// <see cref="Forward(ReadOnlySpan{double})"/> first.
    /// </summary>
    /// <remarks>
    /// This is reverse-mode differentiation. Going backwards, an expression has collected a contribution from
    /// everything that uses it before it passes its own gradient on. One sweep gives the whole gradient, however many
    /// parameters there are.
    /// </remarks>
    public void Backward(Span<double> gradient)
    {
        foreach (var buffer in _gradients)
        {
            buffer?.AsSpan().Clear();
        }

        gradient.Clear();

        if (_gradients[_outputs[0]] is not { } seed)
        {
            return;
        }

        seed[0] = 1;

        for (var i = _outputs[0]; i >= 0; i--)
        {
            if (_gradients[i] is not { } own)
            {
                continue;
            }

            if (_order[i] is ParameterExpr parameter)
            {
                own.CopyTo(gradient.Slice(parameter.Offset, parameter.Length));
            }
            else
            {
                _order[i].Backward(_inputValues[i], _values[i], own, _inputGradients[i]);
            }
        }
    }

    /// <summary>Every expression the outputs need, each once and after its inputs.</summary>
    private static Expr[] InputsFirst(ReadOnlySpan<Expr> outputs)
    {
        var order = new List<Expr>();
        var seen = new HashSet<Expr>(ReferenceEqualityComparer.Instance);

        // An explicit stack, because a long chain of arithmetic would overflow the call stack.
        var pending = new Stack<(Expr Expression, int NextInput)>();

        foreach (var output in outputs)
        {
            if (seen.Add(output))
            {
                pending.Push((output, 0));
            }

            while (pending.TryPop(out var item))
            {
                if (item.NextInput == item.Expression.Inputs.Length)
                {
                    order.Add(item.Expression);
                    continue;
                }

                pending.Push((item.Expression, item.NextInput + 1));
                var input = item.Expression.Inputs[item.NextInput];

                if (seen.Add(input))
                {
                    pending.Push((input, 0));
                }
            }
        }

        return [.. order];
    }
}
