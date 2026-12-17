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

    private static (Nuts Nuts, PhasePoint Start) Start()
    {
        var nuts = new Nuts(new IndependentNormals(), new RandomSource(1, 0), maxTreeDepth: 10)
        {
            InverseMass = [1, 0.4, 5],
        };

        return (nuts, nuts.PointAt([0.5, -0.2, 2]) with { Momentum = [1, -2, 0.3] });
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
