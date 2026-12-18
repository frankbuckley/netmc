using System.Numerics.Tensors;

namespace NetMC;

/// <summary>One point on a trajectory: a position, a momentum, and the log density and gradient at the position.</summary>
internal sealed record PhasePoint(double[] Position, double[] Momentum, double LogDensity, double[] Gradient);

/// <summary>The No-U-Turn Sampler with multinomial sampling along each trajectory.</summary>
/// <remarks>
/// <para>
/// Hamiltonian Monte Carlo treats the negative log density as a landscape. It gives the current position a random
/// momentum and simulates it sliding without friction, so a proposal can be far away and still likely to be accepted.
/// </para>
/// <para>
/// NUTS chooses how long to simulate. It doubles the trajectory, forwards or backwards in time at random, until the
/// two ends start to come back towards each other. Proposals are weighted by the joint density of position and momentum.
/// </para>
/// <para>
/// Hoffman and Gelman (2014), https://jmlr.org/papers/v15/hoffman14a.html, introduced NUTS. The multinomial weights
/// and the turning criterion follow Betancourt (2017), https://arxiv.org/abs/1701.02434.
/// </para>
/// </remarks>
internal sealed class Nuts(
    ILogDensity target, RandomSource random, int maxTreeDepth, CancellationToken cancellationToken = default)
{
    /// <summary>An energy error this large means the simulation has broken down: a divergence.</summary>
    private const double MaxEnergyError = 1000;

    private double _initialEnergy;
    private double _acceptanceSum;
    private int _leapfrogSteps;
    private bool _diverged;

    /// <summary>The time step of the simulation.</summary>
    public double StepSize { get; set; } = 1;

    /// <summary>
    /// The inverse of a diagonal mass matrix. Setting each entry near the parameter's posterior variance puts all the
    /// parameters on a similar scale.
    /// </summary>
    public double[] InverseMass { get; set; } = [.. Enumerable.Repeat(1.0, target.Dimension)];

    /// <summary>Evaluates the target at a position, with no momentum.</summary>
    public PhasePoint PointAt(double[] position)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var gradient = new double[position.Length];
        var logDensity = target.Evaluate(position, gradient);
        return new PhasePoint(position, new double[position.Length], logDensity, gradient);
    }

    /// <summary>Makes one draw, starting from the previous one.</summary>
    public (PhasePoint Point, DrawStatistics Statistics) Next(PhasePoint current)
    {
        var start = WithRandomMomentum(current);
        _initialEnergy = Energy(start);
        _acceptanceSum = 0;
        _leapfrogSteps = 0;
        _diverged = false;

        var trajectory = new Trajectory(start, start, start, start.Momentum, LogWeight: 0);
        var depth = 0;

        while (depth < maxTreeDepth)
        {
            var forwards = random.NextDouble() < 0.5;
            var extension = Extend(forwards ? trajectory.Last : trajectory.First, forwards, depth);

            if (extension is null)
            {
                break;
            }

            depth++;

            // Favouring the new half over the old one moves the draw further from where it started.
            var acceptExtension = Math.Exp(extension.LogWeight - trajectory.LogWeight);
            trajectory = Join(trajectory, extension, forwards, acceptExtension, out var turned);

            if (turned)
            {
                break;
            }
        }

        var statistics = new DrawStatistics(
            trajectory.Proposal.LogDensity,
            _acceptanceSum / Math.Max(1, _leapfrogSteps),
            StepSize,
            depth,
            _leapfrogSteps,
            _diverged);

        return (trajectory.Proposal, statistics);
    }

    /// <summary>
    /// Finds a starting step size by doubling or halving until one step's acceptance probability crosses 0.8.
    /// </summary>
    public double FindReasonableStepSize(PhasePoint current)
    {
        var step = StepSize;
        var direction = 0;

        for (var i = 0; i < 100; i++)
        {
            var start = WithRandomMomentum(current);
            var change = Energy(start) - Energy(Leapfrog(start, step));
            var next = double.IsFinite(change) && change > Math.Log(0.8) ? 1 : -1;

            if (direction != 0 && next != direction)
            {
                break;
            }

            direction = next;
            step *= direction > 0 ? 2 : 0.5;
        }

        return step;
    }

    /// <summary>
    /// Builds 2^depth new points from one end of the trajectory. Returns null if they diverge, or if any part of them
    /// turns back, because the points could not then be reached in the same way from each other.
    /// </summary>
    private Trajectory? Extend(PhasePoint end, bool forwards, int depth)
    {
        if (depth == 0)
        {
            var point = Leapfrog(end, forwards ? StepSize : -StepSize);
            var logWeight = _initialEnergy - Energy(point);

            // An infinite density is a numerical failure too. Accepting it would trap the chain there.
            if (!double.IsFinite(logWeight))
            {
                logWeight = double.NegativeInfinity;
            }

            _leapfrogSteps++;
            _acceptanceSum += Math.Min(1, Math.Exp(logWeight));

            if (logWeight < -MaxEnergyError)
            {
                _diverged = true;
                return null;
            }

            return new Trajectory(point, point, point, point.Momentum, logWeight);
        }

        if (Extend(end, forwards, depth - 1) is not { } near
            || Extend(forwards ? near.Last : near.First, forwards, depth - 1) is not { } far)
        {
            return null;
        }

        // Within an extension, each point is chosen in proportion to its density.
        var chooseFar = 1 / (1 + Math.Exp(near.LogWeight - far.LogWeight));
        var joined = Join(near, far, forwards, chooseFar, out var turned);
        return turned ? null : joined;
    }

    /// <summary>Joins two adjacent trajectories, taking the proposal of the added one with the given probability.</summary>
    private Trajectory Join(
        Trajectory existing, Trajectory added, bool forwards, double chooseAdded, out bool turned)
    {
        var (earlier, later) = forwards ? (existing, added) : (added, existing);
        var momentumSum = new double[earlier.MomentumSum.Length];
        TensorPrimitives.Add(earlier.MomentumSum, later.MomentumSum, momentumSum);

        // Checking across the join as well catches a turn that the two ends alone would miss.
        turned = TurnsBack(earlier.First.Momentum, later.Last.Momentum, momentumSum)
            || TurnsBack(earlier.First.Momentum, later.First.Momentum, earlier.MomentumSum, later.First.Momentum)
            || TurnsBack(earlier.Last.Momentum, later.Last.Momentum, later.MomentumSum, earlier.Last.Momentum);

        return new Trajectory(
            earlier.First,
            later.Last,
            random.NextDouble() < chooseAdded ? added.Proposal : existing.Proposal,
            momentumSum,
            LogSumExp(existing.LogWeight, added.LogWeight));
    }

    /// <summary>
    /// Whether either end has stopped moving in the trajectory's overall direction, which the sum of its momenta gives.
    /// </summary>
    private bool TurnsBack(double[] first, double[] last, double[] momentumSum, double[]? extra = null)
    {
        var atFirst = 0.0;
        var atLast = 0.0;

        for (var i = 0; i < momentumSum.Length; i++)
        {
            // A check across the join includes one extra endpoint. Only the complete trajectory needs a stored sum.
            var direction = InverseMass[i] * (momentumSum[i] + (extra?[i] ?? 0));
            atFirst += direction * first[i];
            atLast += direction * last[i];
        }

        return atFirst <= 0 || atLast <= 0;
    }

    /// <summary>
    /// Simulates one time step: half a step of momentum, a full step of position, then the other half. This order
    /// makes the step reversible and volume-preserving, so errors in the energy stay small over long trajectories.
    /// </summary>
    internal PhasePoint Leapfrog(PhasePoint point, double step)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var dimension = point.Position.Length;
        var position = new double[dimension];
        var momentum = new double[dimension];
        var gradient = new double[dimension];

        for (var i = 0; i < dimension; i++)
        {
            momentum[i] = point.Momentum[i] + (0.5 * step * point.Gradient[i]);
            position[i] = point.Position[i] + (step * InverseMass[i] * momentum[i]);
        }

        var logDensity = target.Evaluate(position, gradient);

        for (var i = 0; i < dimension; i++)
        {
            momentum[i] += 0.5 * step * gradient[i];
        }

        return new PhasePoint(position, momentum, logDensity, gradient);
    }

    /// <summary>Kinetic energy plus potential energy. An exact simulation would not change it.</summary>
    internal double Energy(PhasePoint point)
    {
        var kinetic = 0.0;

        for (var i = 0; i < point.Momentum.Length; i++)
        {
            kinetic += 0.5 * InverseMass[i] * point.Momentum[i] * point.Momentum[i];
        }

        return kinetic - point.LogDensity;
    }

    private PhasePoint WithRandomMomentum(PhasePoint point)
    {
        var momentum = new double[point.Position.Length];

        for (var i = 0; i < momentum.Length; i++)
        {
            momentum[i] = random.NextNormal() / Math.Sqrt(InverseMass[i]);
        }

        return point with { Momentum = momentum };
    }

    /// <summary>log(e^x + e^y), without overflow.</summary>
    private static double LogSumExp(double x, double y)
    {
        var (larger, smaller) = x > y ? (x, y) : (y, x);
        return larger + SpecialFunctions.LogOnePlus(Math.Exp(smaller - larger));
    }

    /// <summary>A run of consecutive points, of which only the ends and the current choice are kept.</summary>
    private sealed record Trajectory(
        PhasePoint First, PhasePoint Last, PhasePoint Proposal, double[] MomentumSum, double LogWeight);
}
