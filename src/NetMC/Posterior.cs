using System.Globalization;
using System.Numerics.Tensors;
using System.Text;

namespace NetMC;

/// <summary>Draws from a posterior distribution, with checks on how well the sampler worked.</summary>
public sealed class Posterior
{
    private readonly List<PosteriorVariable> _variables;
    private readonly DrawStatistics[][] _statistics;

    internal Posterior(IReadOnlyList<TrackedVariable> tracked, ChainResult[] chains, ulong seed)
    {
        Seed = seed;
        _statistics = [.. chains.Select(static chain => chain.Statistics)];

        // [variable][chain], with the elements of each draw side by side.
        var values = tracked
            .Select(variable => chains
                .Select(chain => new double[chain.Positions.Length * variable.Value.Length])
                .ToArray())
            .ToArray();

        Parallel.For(0, chains.Length, chain =>
        {
            var evaluator = new GraphEvaluator([.. tracked.Select(static variable => variable.Value)]);
            var positions = chains[chain].Positions;

            for (var draw = 0; draw < positions.Length; draw++)
            {
                evaluator.Forward(positions[draw]);

                for (var variable = 0; variable < tracked.Count; variable++)
                {
                    var value = evaluator.Value(variable);
                    value.CopyTo(values[variable][chain].AsSpan(draw * value.Length));
                }
            }
        });

        _variables = [.. tracked.Select((variable, i) =>
            new PosteriorVariable(variable.Name, variable.Value.Length, values[i]))];
    }

    /// <summary>The seed that reproduces these draws from the same model and settings.</summary>
    public ulong Seed { get; }

    /// <summary>The number of chains.</summary>
    public int Chains => _statistics.Length;

    /// <summary>The number of draws kept from each chain.</summary>
    public int Draws => _statistics[0].Length;

    /// <summary>The parameters and deterministic quantities, in the order the model added them.</summary>
    public IReadOnlyList<PosteriorVariable> Variables => _variables;

    /// <summary>The number of draws whose simulation broke down. It should be zero.</summary>
    public int Divergences => _statistics.Sum(static chain => chain.Count(static draw => draw.Diverged));

    /// <summary>The draws of one variable.</summary>
    public PosteriorVariable this[string name] =>
        _variables.Find(variable => variable.Name == name)
        ?? throw new KeyNotFoundException($"The model has no parameter or deterministic quantity named '{name}'.");

    /// <summary>What the sampler did to make each draw of a chain.</summary>
    public IReadOnlyList<DrawStatistics> Statistics(int chain) => _statistics[chain];

    /// <summary>Estimates and diagnostics for each element of each variable.</summary>
    public IReadOnlyList<ElementSummary> Summary() =>
        [.. _variables.SelectMany(static variable => Enumerable.Range(0, variable.Length).Select(variable.Summary))];

    /// <summary>The summary as a table.</summary>
    public override string ToString()
    {
        var rows = Summary();
        var width = Math.Max("variable".Length, rows.Max(static row => row.Name.Length));
        var text = new StringBuilder();
        var culture = CultureInfo.InvariantCulture;

        text.Append("variable".PadRight(width))
            .AppendLine("       mean         sd         5%        95%      ess   r-hat");

        foreach (var row in rows)
        {
            text.Append(row.Name.PadRight(width))
                .Append(culture, $" {row.Mean,10:G4} {row.StandardDeviation,10:G4}")
                .Append(culture, $" {row.Lower,10:G4} {row.Upper,10:G4}")
                .AppendLine(culture, $" {row.EffectiveSampleSize,8:F0} {row.RHat,7:F3}");
        }

        text.Append(culture, $"{Chains} chains of {Draws} draws, {Divergences} divergences, seed {Seed}");
        return text.ToString();
    }
}

/// <summary>The posterior draws of one scalar or vector.</summary>
public sealed class PosteriorVariable
{
    private readonly double[][] _chains;

    internal PosteriorVariable(string name, int length, double[][] chains)
    {
        Name = name;
        Length = length;
        _chains = chains;
    }

    /// <summary>The name given in the model.</summary>
    public string Name { get; }

    /// <summary>The number of elements.</summary>
    public int Length { get; }

    /// <summary>The draws of one element, separately for each chain.</summary>
    public IReadOnlyList<double[]> ByChain(int element = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(element);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(element, Length);

        return [.. _chains.Select(chain =>
        {
            var draws = new double[chain.Length / Length];

            for (var i = 0; i < draws.Length; i++)
            {
                draws[i] = chain[(i * Length) + element];
            }

            return draws;
        })];
    }

    /// <summary>The draws of one element from all the chains together.</summary>
    public double[] Draws(int element = 0) => [.. ByChain(element).SelectMany(static chain => chain)];

    /// <summary>Estimates and diagnostics for one element.</summary>
    public ElementSummary Summary(int element = 0)
    {
        var chains = ByChain(element);
        double[] draws = [.. chains.SelectMany(static chain => chain)];
        Array.Sort(draws);

        return new ElementSummary(
            Length == 1 ? Name : $"{Name}[{element}]",
            TensorPrimitives.Average<double>(draws),
            Math.Sqrt(NetMC.Statistics.Variance(draws)),
            NetMC.Statistics.Quantile(draws, 0.05),
            NetMC.Statistics.Quantile(draws, 0.95),
            ChainDiagnostics.EffectiveSampleSize(chains),
            ChainDiagnostics.SplitRHat(chains));
    }
}

/// <summary>Estimates and diagnostics for one number in a model.</summary>
/// <param name="Name">The variable's name, with an index if it is a vector.</param>
/// <param name="Mean">The posterior mean.</param>
/// <param name="StandardDeviation">The posterior standard deviation.</param>
/// <param name="Lower">The 5% quantile.</param>
/// <param name="Upper">The 95% quantile.</param>
/// <param name="EffectiveSampleSize">See <see cref="ChainDiagnostics.EffectiveSampleSize"/>.</param>
/// <param name="RHat">See <see cref="ChainDiagnostics.SplitRHat"/>.</param>
public sealed record ElementSummary(
    string Name,
    double Mean,
    double StandardDeviation,
    double Lower,
    double Upper,
    double EffectiveSampleSize,
    double RHat);
