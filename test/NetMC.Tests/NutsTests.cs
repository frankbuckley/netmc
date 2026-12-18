namespace NetMC.Tests;

/// <summary>Checks the parts of NUTS that can be wrong without visibly changing a posterior.</summary>
public class NutsTests
{
    private static readonly double[] s_sd = [1, 0.5, 3];

    [Fact]
    public void Reversing_a_step_returns_to_the_start()
    {
        var (nuts, start) = Start();

        var end = nuts.Leapfrog(nuts.Leapfrog(start, 0.3), -0.3);

        for (var i = 0; i < s_sd.Length; i++)
        {
            Assert.Equal(start.Position[i], end.Position[i], 1e-12);
            Assert.Equal(start.Momentum[i], end.Momentum[i], 1e-12);
        }
    }

    /// <summary>The leapfrog method's error over a fixed time is proportional to the square of its step.</summary>
    [Fact]
    public void Halving_the_step_quarters_the_energy_error()
    {
        var (nuts, start) = Start();

        Assert.Equal(4, EnergyError(steps: 50) / EnergyError(steps: 100), 0.1);

        double EnergyError(int steps)
        {
            var point = start;

            for (var i = 0; i < steps; i++)
            {
                point = nuts.Leapfrog(point, 1.0 / steps);
            }

            return Math.Abs(nuts.Energy(point) - nuts.Energy(start));
        }
    }

    [Fact]
    public void Trajectories_stop_once_they_turn_back()
    {
        var model = new Model();
        model.Normal("x", 0, 1, new Dimension("x", 5));
        var posterior = model.Sample(draws: 500, seed: 1);

        // In these units the trajectory turns after about half an orbit, a time of pi.
        var statistics = Enumerable.Range(0, posterior.Chains).SelectMany(posterior.Statistics);
        Assert.All(statistics, draw => Assert.True(draw.LeapfrogSteps * draw.StepSize < 4 * Math.PI));
    }

    [Theory]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.NaN)]
    public void A_non_finite_proposal_diverges_and_leaves_the_chain_at_the_start(double logDensity)
    {
        var nuts = new Nuts(new TestDensity(logDensity), new RandomSource(1, 0), maxTreeDepth: 4);
        var start = nuts.PointAt([0]);

        var (point, statistics) = nuts.Next(start);

        Assert.True(statistics.Diverged);
        Assert.Equal(0, statistics.AcceptanceProbability);
        Assert.Equal(1, statistics.LeapfrogSteps);
        Assert.Equal(start.Position, point.Position);
        Assert.True(nuts.FindReasonableStepSize(start) < 1);
    }

    [Fact]
    public void Cancellation_during_a_trajectory_stops_before_the_next_step()
    {
        using var source = new CancellationTokenSource();
        var target = new TestDensity(0, source);
        var nuts = new Nuts(target, new RandomSource(1, 0), maxTreeDepth: 4, source.Token);
        var start = nuts.PointAt([0]);

        Assert.Throws<OperationCanceledException>(() => nuts.Next(start));
        Assert.Equal(2, target.Evaluations);
    }

    /// <summary>
    /// Starts from exact draws of Neal's funnel and takes a few steps too long for its neck. A correct sampler leaves
    /// the distribution of the draws unchanged, however many trajectories diverge.
    /// </summary>
    [Fact]
    public void Draws_keep_the_exact_distribution_even_when_trajectories_diverge()
    {
        const int Repeats = 40_000;
        var random = new RandomSource(seed: 1, stream: 0);
        var nuts = new Nuts(new Funnel(), random, maxTreeDepth: 10) { StepSize = 0.8 };
        var divergences = 0;
        var changes = new double[3][];

        for (var i = 0; i < changes.Length; i++)
        {
            changes[i] = new double[Repeats];
        }

        for (var repeat = 0; repeat < Repeats; repeat++)
        {
            var logVariance = 3 * random.NextNormal();
            var sd = Math.Exp(logVariance / 2);
            double[] start = [logVariance, sd * random.NextNormal(), sd * random.NextNormal(), sd * random.NextNormal()];
            var point = nuts.PointAt(start);

            for (var draw = 0; draw < 3; draw++)
            {
                (point, var statistics) = nuts.Next(point);
                divergences += statistics.Diverged ? 1 : 0;
            }

            changes[0][repeat] = point.Position[0] - start[0];
            changes[1][repeat] = (point.Position[0] * point.Position[0]) - (start[0] * start[0]);
            changes[2][repeat] = Funnel.SquaredDistance(point.Position) - Funnel.SquaredDistance(start);
        }

        Assert.InRange(divergences, Repeats / 4, Repeats);
        Assert.All(changes, change =>
        {
            var standardError = Math.Sqrt(Statistics.Variance(change) / Repeats);
            Assert.Equal(0, change.Average(), 4 * standardError);
        });
    }

    private static (Nuts Nuts, PhasePoint Start) Start()
    {
        var nuts = new Nuts(new IndependentNormals(), new RandomSource(1, 0), maxTreeDepth: 10)
        {
            InverseMass = [1, 0.4, 5],
        };

        return (nuts, nuts.PointAt([0.5, -0.2, 2]) with { Momentum = [1, -2, 0.3] });
    }

    /// <summary>The first element is normal with sd 3, and is the log variance of the other three.</summary>
    private sealed class Funnel : ILogDensity
    {
        public int Dimension => 4;

        /// <summary>The squared distance of the last three elements from zero, in standard deviations.</summary>
        public static double SquaredDistance(ReadOnlySpan<double> position) =>
            ((position[1] * position[1]) + (position[2] * position[2]) + (position[3] * position[3]))
            * Math.Exp(-position[0]);

        public double Evaluate(ReadOnlySpan<double> position, Span<double> gradient)
        {
            var squaredDistance = SquaredDistance(position);
            gradient[0] = (-position[0] / 9) - 1.5 + (0.5 * squaredDistance);

            for (var i = 1; i < position.Length; i++)
            {
                gradient[i] = -position[i] * Math.Exp(-position[0]);
            }

            return (-position[0] * position[0] / 18) - (1.5 * position[0]) - (0.5 * squaredDistance);
        }
    }

    private sealed class TestDensity(double proposalLogDensity, CancellationTokenSource? cancel = null) : ILogDensity
    {
        public int Dimension => 1;

        public int Evaluations { get; private set; }

        public double Evaluate(ReadOnlySpan<double> position, Span<double> gradient)
        {
            Evaluations++;
            gradient[0] = 0;

            if (position[0] == 0)
            {
                return 0;
            }

            cancel?.Cancel();
            return proposalLogDensity;
        }
    }

    private sealed class IndependentNormals : ILogDensity
    {
        public int Dimension => s_sd.Length;

        public double Evaluate(ReadOnlySpan<double> position, Span<double> gradient)
        {
            var logDensity = 0.0;

            for (var i = 0; i < position.Length; i++)
            {
                var z = position[i] / s_sd[i];
                logDensity -= 0.5 * z * z;
                gradient[i] = -z / s_sd[i];
            }

            return logDensity;
        }
    }
}
