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
    public static Expr Log(Expr x) => RewriteLog(Checked(x)) ?? Fold(new LogExpr(x));

    /// <summary>log(1 - x) for each element, accurate when x is near zero.</summary>
    /// <remarks>When x is a <see cref="Sigmoid"/>, this uses 1 - sigmoid(u) = sigmoid(-u).</remarks>
    public static Expr LogOneMinus(Expr x) =>
        RewriteLogOneMinus(Checked(x)) ?? Fold(new LogOneMinusExpr(x));

    /// <summary>The inverse logit, 1 / (1 + e^-x), which maps any number to a probability.</summary>
    public static Expr Sigmoid(Expr x) => Fold(new SigmoidExpr(Checked(x)));

    /// <summary>The log odds, log(x / (1 - x)), which maps a probability to any number. It undoes <see cref="Sigmoid"/>.</summary>
    public static Expr Logit(Expr x) =>
        Rewrite<SigmoidExpr>(Checked(x), static u => u) ?? (Log(x) - LogOneMinus(x));

    /// <summary>The logarithm of <see cref="Sigmoid"/>.</summary>
    public static Expr LogSigmoid(Expr x) => Fold(new LogSigmoidExpr(Checked(x)));

    /// <summary>The logarithm of the gamma function, for positive elements.</summary>
    public static Expr LogGamma(Expr x) => Fold(new LogGammaExpr(Checked(x)));

    /// <summary>Each element multiplied by itself.</summary>
    public static Expr Square(Expr x) => Multiply(x, x);

    /// <summary>The sum of the elements.</summary>
    public static Expr Sum(Expr x) => Checked(x).Length == 1 ? x : Fold(new SumExpr(x));

    /// <summary>
    /// The matrix product: for each row, the sum of its numbers multiplied by the elements of <paramref name="vector"/>.
    /// </summary>
    public static Expr Dot(Matrix matrix, Expr vector) => Fold(new DotExpr(matrix, Checked(vector)));

    /// <summary>
    /// 1 - x for each element. When x is a <see cref="Sigmoid"/>, this does not round to zero as x approaches 1.
    /// </summary>
    internal static Expr OneMinus(Expr x) =>
        Rewrite<SigmoidExpr>(Checked(x), static u => Sigmoid(-u)) ?? (1 - x);

    /// <summary>
    /// The logarithm of x to the power n. When n is 0 it is 0, even if x has rounded to 0: log(x) alone would then be
    /// infinite, and 0 times infinity is not a number.
    /// </summary>
    /// <param name="x">The base, or its complement.</param>
    /// <param name="n">The exponent.</param>
    /// <param name="complement">Use 1 - x as the base, retaining precision for small x.</param>
    internal static Expr LogPower(Expr x, Expr n, bool complement = false)
    {
        var log = complement ? RewriteLogOneMinus(Checked(x)) : RewriteLog(Checked(x));

        if (log is not null)
        {
            return new LogPowerFromLogExpr(log, Checked(n));
        }

        var length = BroadcastLength(x, n);
        return Fold(new LogPowerExpr(Broadcast(x, length), Broadcast(n, length), complement));
    }

    /// <summary>
    /// The logarithm of the rising power x (x + 1) ... (x + n - 1), which is log Γ(x + n) - log Γ(x). When x is large,
    /// subtracting those two would leave little but their rounding errors.
    /// </summary>
    internal static Expr LogRisingPower(Expr x, Expr n)
    {
        var length = BroadcastLength(Checked(x), Checked(n));
        return Fold(new LogRisingPowerExpr(Broadcast(x, length), Broadcast(n, length)));
    }

    /// <summary>The log of the rising power of x times y, when x can round to zero.</summary>
    internal static Expr LogRisingPowerOfProduct(Expr x, Expr y, Expr n)
    {
        var product = x * y;
        if (n is not Constant counts || RewriteLog(x) is not { } logX)
        {
            return LogRisingPower(product, n);
        }

        // Only the first factor can underflow. Take its log before multiplying and start the remaining
        // product at 1 + xy. An observed count of zero has no first factor.
        var first = new double[counts.Length];
        for (var i = 0; i < first.Length; i++)
        {
            first[i] = counts.Values[i] > 0 ? 1 : 0;
        }

        Expr present = first;
        return new LogPowerFromLogExpr(logX + Log(y), present) + LogRisingPower(1 + product, n - present);
    }

    internal static Expr Add(Expr left, Expr right) => Fold(new AddExpr(Checked(left), Checked(right)));

    internal static Expr Multiply(Expr left, Expr right) => Fold(new MultiplyExpr(Checked(left), Checked(right)));

    internal static Expr Reciprocal(Expr x) => Fold(new ReciprocalExpr(Checked(x)));

    internal static Expr Gather(Expr source, ReadOnlySpan<int> indices)
    {
        var gather = new GatherExpr(source, indices);

        if (source is not GatherExpr inner)
        {
            return Fold(gather);
        }

        // An index into an index is a single index into the original.
        var combined = new int[indices.Length];

        for (var i = 0; i < combined.Length; i++)
        {
            combined[i] = inner.Indices[indices[i]];
        }

        return new GatherExpr(inner.Inputs[0], combined);
    }

    /// <summary>One element of a broadcast input. A scalar applies to every element.</summary>
    internal static double Element(ReadOnlySpan<double> values, int index) => values[values.Length == 1 ? 0 : index];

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

    /// <summary>Repeats a scalar to fill a vector.</summary>
    private static Expr Broadcast(Expr x, int length) => x.Length == length ? x : Gather(x, new int[length]);

    private static Expr? RewriteLog(Expr x) =>
        Rewrite<ExpExpr>(x, static u => u) ?? Rewrite<SigmoidExpr>(x, LogSigmoid);

    private static Expr? RewriteLogOneMinus(Expr x) => Rewrite<SigmoidExpr>(x, static u => LogSigmoid(-u));

    /// <summary>
    /// If x is <typeparamref name="TFunction"/> of some u, or elements picked from it by an index, returns
    /// <paramref name="rewrite"/> of u in its place. Otherwise returns null.
    /// </summary>
    private static Expr? Rewrite<TFunction>(Expr x, Func<Expr, Expr> rewrite)
        where TFunction : Expr
    {
        if (x is TFunction function)
        {
            return rewrite(function.Inputs[0]);
        }

        if (x is GatherExpr gather && gather.Inputs[0] is TFunction source)
        {
            // Indexing before or after gives the same result. Choose the order that rewrites fewer elements.
            return gather.Length < source.Length
                ? rewrite(Gather(source.Inputs[0], gather.Indices))
                : Gather(rewrite(source.Inputs[0]), gather.Indices);
        }

        return null;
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

        return Constant.Evaluate(expression, inputs);
    }

    private static Expr Checked(Expr x)
    {
        ArgumentNullException.ThrowIfNull(x);
        return x;
    }
}
