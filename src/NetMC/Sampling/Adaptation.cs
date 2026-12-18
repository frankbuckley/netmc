namespace NetMC;

/// <summary>Tunes the step size until the average acceptance probability reaches a target.</summary>
/// <remarks>
/// Dual averaging, from section 3.2 of Hoffman and Gelman (2014), with their constants. Early steps vary widely to
/// find the right range. <see cref="Averaged"/> smooths them, and gives later steps more weight.
/// </remarks>
internal sealed class StepSizeAdaptation(double targetAccept)
{
    private const double Shrinkage = 0.05;
    private const double EarlyDamping = 10;
    private const double AveragingDecay = 0.75;

    private double _centre;
    private double _averageError;
    private double _averageLogStep;
    private int _count;

    /// <summary>The smoothed step size, to use once adaptation ends.</summary>
    public double Averaged => Math.Exp(_averageLogStep);

    /// <summary>Starts again from a step size, aiming a little above it because larger steps are cheaper.</summary>
    public void Restart(double stepSize)
    {
        _centre = Math.Log(10 * stepSize);
        _averageError = 0;
        _averageLogStep = Math.Log(stepSize);
        _count = 0;
    }

    /// <summary>Takes the last draw's acceptance probability and returns the next step size to try.</summary>
    public double Update(double acceptance)
    {
        _count++;
        var errorWeight = 1 / (_count + EarlyDamping);
        _averageError += errorWeight * (targetAccept - acceptance - _averageError);

        var logStep = _centre - (Math.Sqrt(_count) / Shrinkage * _averageError);
        var stepWeight = Math.Pow(_count, -AveragingDecay);
        _averageLogStep += stepWeight * (logStep - _averageLogStep);
        return Math.Exp(logStep);
    }
}

/// <summary>Estimates each parameter's posterior variance from warm-up draws, for the mass matrix.</summary>
/// <remarks>Welford's running calculation, which stays accurate when the mean is large.</remarks>
internal sealed class VarianceEstimator(int dimension)
{
    private readonly double[] _mean = new double[dimension];
    private readonly double[] _sumOfSquares = new double[dimension];
    private int _count;

    public void Add(ReadOnlySpan<double> position)
    {
        _count++;

        for (var i = 0; i < _mean.Length; i++)
        {
            var difference = position[i] - _mean[i];
            _mean[i] += difference / _count;
            _sumOfSquares[i] += difference * (position[i] - _mean[i]);
        }
    }

    /// <summary>The variances, pulled slightly towards a small value because few draws give noisy estimates.</summary>
    public double[] Estimate()
    {
        var weight = _count / (_count + 5.0);
        var result = new double[_mean.Length];

        for (var i = 0; i < result.Length; i++)
        {
            result[i] = (weight * _sumOfSquares[i] / Math.Max(1, _count - 1)) + ((1 - weight) * 1e-3);
        }

        return result;
    }
}

/// <summary>Divides warm-up into stages, as Stan does.</summary>
/// <remarks>
/// First the chain finds the bulk of the posterior. Then, in windows that double in length, it estimates the variances
/// from each window alone, so that early draws are forgotten. Last, it settles the step size for the final variances.
/// https://mc-stan.org/docs/reference-manual/mcmc.html describes the schedule.
/// </remarks>
internal sealed class WarmupSchedule
{
    private const int MinimumForWindows = 20;

    private readonly HashSet<int> _windowEnds = [];
    private readonly int _windowsStart;
    private readonly int _windowsEnd;

    public WarmupSchedule(int tune)
    {
        if (tune < MinimumForWindows)
        {
            return;
        }

        var (initial, window, final) = tune >= 150
            ? (75, 25, 50)
            : ((int)(0.15 * tune), tune - (int)(0.15 * tune) - (int)(0.1 * tune), (int)(0.1 * tune));

        _windowsStart = initial;
        _windowsEnd = tune - final;

        for (var end = initial + window; ; end += window)
        {
            // If the window after this one would not fit, this one takes all the draws that are left.
            if (end + (2L * window) > _windowsEnd)
            {
                _windowEnds.Add(_windowsEnd);
                return;
            }

            _windowEnds.Add(end);
            window *= 2;
        }
    }

    /// <summary>Whether a warm-up draw, counted from zero, belongs to a variance window.</summary>
    public bool IsInWindow(int draw) => draw >= _windowsStart && draw < _windowsEnd;

    /// <summary>Whether a window is complete once this draw has been added.</summary>
    public bool EndsWindow(int draw) => _windowEnds.Contains(draw + 1);
}
