namespace NetMC;

/// <summary>A probability distribution whose parameters can themselves be model expressions.</summary>
public abstract class Distribution
{
    /// <summary>The length of one draw: the common length of the distribution's parameters.</summary>
    public abstract int Length { get; }

    /// <summary>The values the distribution allows.</summary>
    public abstract Support Support { get; }

    /// <summary>The log density, or log probability, of each element of <paramref name="value"/>.</summary>
    public abstract Expr LogDensity(Expr value);

    /// <summary>Throws when observed data could not have come from this distribution.</summary>
    internal virtual void CheckObserved(Constant observed)
    {
        foreach (var value in observed.Values)
        {
            var allowed = Support switch
            {
                Support.Real => double.IsFinite(value),
                Support.Positive => value >= 0 && double.IsFinite(value),
                Support.UnitInterval => value is > 0 and < 1,
                Support.Count => value >= 0 && double.IsInteger(value),
                _ => throw new InvalidOperationException($"Unknown support {Support}."),
            };

            if (!allowed)
            {
                throw new ArgumentException($"{GetType().Name} does not allow the value {value}.", nameof(observed));
            }
        }
    }
}

/// <summary>The values a distribution allows.</summary>
public enum Support
{
    /// <summary>Any real number.</summary>
    Real,

    /// <summary>Zero and above.</summary>
    Positive,

    /// <summary>Between 0 and 1.</summary>
    UnitInterval,

    /// <summary>Whole numbers from zero. These can be observed, but NUTS cannot sample them.</summary>
    Count,
}
