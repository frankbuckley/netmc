namespace NetMC;

/// <summary>Mathematical functions of model expressions. Import them with <c>using static NetMC.Functions;</c>.</summary>
public static class Functions
{
    /// <summary>e raised to the power of each element.</summary>
    public static Expr Exp(Expr x) => Fold(new ExpExpr(Checked(x)));

    /// <summary>The natural logarithm of each element.</summary>
    /// <remarks>
    /// The logarithms of <see cref="Exp"/> and <see cref="Sigmoid"/> are rewritten. Calculated directly, the inner
    /// function can round to zero, which would turn a usable log density into an infinity.
    /// </remarks>
    public static Expr Log(Expr x) => Checked(x) switch
    {
        ExpExpr exp => exp.Inputs[0],
        SigmoidExpr sigmoid => LogSigmoid(sigmoid.Inputs[0]),
        _ => Fold(new LogExpr(x)),
    };

    /// <summary>log(1 - x) for each element, accurate when x is near zero.</summary>
    /// <remarks>When x is a <see cref="Sigmoid"/>, this uses 1 - sigmoid(u) = sigmoid(-u).</remarks>
    public static Expr LogOneMinus(Expr x) => Checked(x) is SigmoidExpr sigmoid
        ? LogSigmoid(-sigmoid.Inputs[0])
        : Fold(new LogOneMinusExpr(x));

    /// <summary>The inverse logit, 1 / (1 + e^-x), which maps any number to a probability.</summary>
    public static Expr Sigmoid(Expr x) => Fold(new SigmoidExpr(Checked(x)));

    /// <summary>The logarithm of <see cref="Sigmoid"/>.</summary>
    public static Expr LogSigmoid(Expr x) => Fold(new LogSigmoidExpr(Checked(x)));

    /// <summary>The logarithm of the gamma function, for positive elements.</summary>
    public static Expr LogGamma(Expr x) => Fold(new LogGammaExpr(Checked(x)));

    /// <summary>Each element multiplied by itself.</summary>
    public static Expr Square(Expr x) => Multiply(x, x);

    /// <summary>The sum of the elements.</summary>
    public static Expr Sum(Expr x) => Checked(x).Length == 1 ? x : Fold(new SumExpr(x));

    internal static Expr Add(Expr left, Expr right) => Fold(new AddExpr(Checked(left), Checked(right)));

    internal static Expr Multiply(Expr left, Expr right) => Fold(new MultiplyExpr(Checked(left), Checked(right)));

    internal static Expr Reciprocal(Expr x) => Fold(new ReciprocalExpr(Checked(x)));

    internal static Expr Gather(Expr source, ReadOnlySpan<int> indices) => Fold(new GatherExpr(source, indices));

    /// <summary>The length of an expression over inputs of these lengths.</summary>
    internal static int BroadcastLength(params ReadOnlySpan<Expr> inputs)
    {
        var length = 1;

        foreach (var input in inputs)
        {
            if (input.Length == 1 || input.Length == length)
            {
                continue;
            }

            if (length != 1)
            {
                throw new ArgumentException(
                    $"Cannot combine lengths {length} and {input.Length}. Lengths must match, unless one of them is 1.");
            }

            length = input.Length;
        }

        return length;
    }

    /// <summary>Calculates an expression of constants now, so that the sampler does not repeat it.</summary>
    private static Expr Fold(Expr expression)
    {
        var inputs = new double[expression.Inputs.Length][];

        for (var i = 0; i < inputs.Length; i++)
        {
            if (expression.Inputs[i] is not Constant constant)
            {
                return expression;
            }

            inputs[i] = constant.Buffer;
        }

        var value = new double[expression.Length];
        expression.Forward(inputs, value);
        return new Constant(value);
    }

    private static Expr Checked(Expr x)
    {
        ArgumentNullException.ThrowIfNull(x);
        return x;
    }
}
