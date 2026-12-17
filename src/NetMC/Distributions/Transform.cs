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
}
