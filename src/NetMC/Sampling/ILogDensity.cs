namespace NetMC;

/// <summary>A log density the sampler can explore. It does not need to be normalised.</summary>
/// <remarks>Implementations can reuse buffers, so an instance is for one thread at a time.</remarks>
public interface ILogDensity
{
    /// <summary>The number of parameters.</summary>
    int Dimension { get; }

    /// <summary>Returns the log density at a position, and writes its gradient there.</summary>
    double Evaluate(ReadOnlySpan<double> position, Span<double> gradient);
}
