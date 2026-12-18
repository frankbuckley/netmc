using static NetMC.Functions;

namespace NetMC;

/// <summary>Maps the unbounded numbers NUTS moves through onto the values a parameter allows.</summary>
/// <remarks>
/// Stretching the scale changes the density. The log Jacobian, the log of the mapping's derivative, corrects for it.
/// Without it the sampler would appear to work and give wrong answers.
/// </remarks>
internal static class Transform
{
    /// <summary>The parameter on its own scale, and the log Jacobian of each element, or null if it is zero.</summary>
    public static (Expr Value, Expr? LogJacobian) Constrain(Expr unconstrained, Support support) => support switch
    {
        Support.Real => (unconstrained, null),
        Support.Positive => (Exp(unconstrained), unconstrained),
        Support.UnitInterval => (Sigmoid(unconstrained), LogSigmoid(unconstrained) + LogSigmoid(-unconstrained)),
        _ => throw new ArgumentException(
            "NUTS needs a gradient, so it cannot sample a parameter that takes whole numbers.", nameof(support)),
    };

    /// <summary>The unbounded number that <see cref="Constrain"/> maps onto a value. It undoes the mapping.</summary>
    public static double Unconstrain(double value, Support support) => support switch
    {
        Support.Real => value,
        Support.Positive => Math.Log(value),

        // The log odds. Taking log(1 - x) as its own term keeps the digits of a value near 0.
        Support.UnitInterval => Math.Log(value) - SpecialFunctions.LogOnePlus(-value),
        _ => throw new ArgumentException(
            "NUTS needs a gradient, so it cannot sample a parameter that takes whole numbers.", nameof(support)),
    };
}
