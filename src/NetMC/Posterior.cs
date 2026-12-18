using System.Globalization;
using System.Numerics.Tensors;
using System.Text;

namespace NetMC;

/// <summary>Draws from a posterior distribution, with checks on how well the sampler worked.</summary>
/// <remarks>
/// Draws from <see cref="Model.Sample"/> all count the same. An update with data assigns weights, and smooths the
/// largest of them as <see cref="ParetoSmoothing"/> describes. Summaries use the smoothed weights automatically. Pair
/// raw draws with <see cref="Weights"/> when calculating your own estimates, and check <see cref="ParetoK"/>.
/// </remarks>
public sealed class Posterior
{
    private readonly DrawStatistics[][] _statistics;
    private readonly double[][]? _weights;

    // The log of each draw's weight is known only up to a constant. Null means that every draw weighs the same.
    internal Posterior(
        IReadOnlyList<VariableDraws> variables,
        DrawStatistics[][] statistics,
        double[][]? logWeights,
        ulong seed,
        int updates,
        int moves = 0)
    {
        Seed = seed;
        Updates = updates;
        Moves = moves;
        _statistics = statistics;
        LogWeights = logWeights;
        ParetoK = double.NaN;

        if (logWeights is not null)
        {
            // Keep the weights as they are, so that a later update multiplies the exact ratios. Smooth them afresh
            // each time, for the estimates.
            Check(logWeights);
            (var smoothed, ParetoK) = ParetoSmoothing.SmoothChains(logWeights);
            _weights = Normalise(smoothed);
        }

        Variables = [.. variables.Select(variable => new PosteriorVariable(variable, _weights))];
        Draws = variables[0].Chains[0].Length / variables[0].Length;
    }

    // Selecting columns changes neither the draws nor their weights. Share both, including the normalised weights.
    private Posterior(Posterior source, string[] names)
    {
        Seed = source.Seed;
        Updates = source.Updates;
        Moves = source.Moves;
        Draws = source.Draws;
        _statistics = source._statistics;
        LogWeights = source.LogWeights;
        ParetoK = source.ParetoK;
        _weights = source._weights;
        Variables = [.. names.Distinct().Select(name => source[name])];
    }

    /// <summary>
    /// The seed used to generate these draws. Repeating a run also requires the same model, settings and numerical
    /// environment. An update needs the same fit.
    /// </summary>
    public ulong Seed { get; }

    /// <summary>The number of chains.</summary>
    public int Chains => _statistics.Length;

    /// <summary>The number of draws in each chain.</summary>
    public int Draws { get; }

    /// <summary>Whether the draws have weights, as those from <see cref="Model.Update"/> do when it is given data.</summary>
    public bool IsWeighted => _weights is not null;

    /// <summary>The parameters and deterministic quantities, in the order the model added them.</summary>
    public IReadOnlyList<PosteriorVariable> Variables { get; }

    /// <summary>
    /// The number of draws whose simulation broke down. It should be zero. For an update, it counts the fit's draws.
    /// </summary>
    public int Divergences => _statistics.Sum(static chain => chain.Count(static draw => draw.Diverged));

    /// <summary>
    /// How many times an update moved each draw after resampling them: 0 unless the weights were too uneven. See
    /// <see cref="Model.Update"/>. Moved draws have no weights, and their effective sample size and R-hat say how far
    /// the moves spread them.
    /// </summary>
    public int Moves { get; }

    /// <summary>
    /// How heavy the tail of the weights is: the shape of a generalised Pareto distribution fitted to the largest. See
    /// <see cref="ParetoSmoothing"/>. NaN if the draws are not weighted.
    /// </summary>
    /// <remarks>
    /// Estimates are reliable if it is no more than <see cref="ParetoSmoothing.Threshold"/> for the number of draws,
    /// and never above 0.7. Higher values mean that a few draws carry most of the weight. Fit again with all the data.
    /// </remarks>
    public double ParetoK { get; }

    /// <summary>The log of each draw's weight before smoothing, known only up to a constant. Null if unweighted.</summary>
    internal double[][]? LogWeights { get; }

    /// <summary>Whether the draws are unweighted, or the smoothed weights give reliable estimates.</summary>
    internal bool HasReliableWeights => !IsWeighted || ParetoK <= ParetoKThreshold;

    private double ParetoKThreshold => ParetoSmoothing.Threshold((long)Chains * Draws);

    internal DrawStatistics[][] AllStatistics => _statistics;

    /// <summary>
    /// How many updates lie between these draws and the fit: 0 for the fit itself. An update uses it to take random
    /// numbers that no earlier step took, so that one seed can serve the fit and every update.
    /// </summary>
    internal int Updates { get; }

    /// <summary>The draws of one variable.</summary>
    public PosteriorVariable this[string name] =>
        Variables.FirstOrDefault(variable => variable.Name == name)
        ?? throw new KeyNotFoundException($"The model has no parameter or deterministic quantity named '{name}'.");

    /// <summary>Reads draws that <see cref="Save(string)"/> wrote.</summary>
    /// <exception cref="InvalidDataException">The file does not hold draws that this version can read.</exception>
    public static Posterior Load(string path)
    {
        using var stream = File.OpenRead(path);
        return Load(stream);
    }

    /// <summary>Reads draws that <see cref="Save(Stream)"/> wrote. The stream stays open.</summary>
    /// <remarks>Loading materialises the arrays in memory. Limit the size of untrusted inputs before loading.</remarks>
    /// <exception cref="InvalidDataException">The stream does not hold draws that this version can read.</exception>
    public static Posterior Load(Stream stream) => SavedDraws.Read(stream);

    /// <summary>Writes the draws to a file as JSON, so that another program can use them without fitting again.</summary>
    public void Save(string path)
    {
        using var stream = File.Create(path);
        Save(stream);
    }

    /// <summary>Writes the draws as JSON.</summary>
    public void Save(Stream stream) => SavedDraws.Write(this, stream);

    /// <summary>
    /// The same draws, with only the named variables, in the order given. An update needs the values that describe
    /// the population and not those of every member the fit had, so keeping only those makes a much smaller file.
    /// </summary>
    /// <exception cref="KeyNotFoundException">The draws have no variable with one of the names.</exception>
    public Posterior Keep(params string[] names)
    {
        ArgumentNullException.ThrowIfNull(names);

        if (names.Length == 0)
        {
            throw new ArgumentException("Name at least one variable to keep.", nameof(names));
        }

        return new Posterior(this, names);
    }

    /// <summary>
    /// What the sampler did to make each draw of a chain. For an update, these describe the fit it started from.
    /// </summary>
    public IReadOnlyList<DrawStatistics> Statistics(int chain) => Array.AsReadOnly(_statistics[chain]);

    /// <summary>
    /// The weight of each draw, in the order of <see cref="PosteriorVariable.Draws"/>. The weights add up to 1. The
    /// largest are smoothed: see <see cref="ParetoSmoothing"/>.
    /// </summary>
    public double[] Weights()
    {
        if (_weights is not null)
        {
            return [.. _weights.SelectMany(static chain => chain)];
        }

        var result = new double[checked(Chains * Draws)];
        Array.Fill(result, 1.0 / result.Length);
        return result;
    }

    /// <summary>Estimates and diagnostics for each element of each variable.</summary>
    public IReadOnlyList<ElementSummary> Summary() =>
        [.. Variables.SelectMany(static variable => Enumerable.Range(0, variable.Length).Select(variable.Summary))];

    /// <summary>The summary as a table.</summary>
    public override string ToString()
    {
        var rows = Summary();
        var width = Math.Max("variable".Length, rows.Max(static row => row.Name.Length));
        var text = new StringBuilder();
        var culture = CultureInfo.InvariantCulture;

        // R-hat compares chains of equal draws, so weighted draws have none.
        text.Append("variable".PadRight(width))
            .Append("       mean         sd         5%        95%      ess")
            .AppendLine(IsWeighted ? string.Empty : "   r-hat");

        foreach (var row in rows)
        {
            text.Append(row.Name.PadRight(width))
                .Append(culture, $" {row.Mean,10:G4} {row.StandardDeviation,10:G4}")
                .Append(culture, $" {row.Lower,10:G4} {row.Upper,10:G4}")
                .Append(culture, $" {row.EffectiveSampleSize,8:F0}")
                .AppendLine(IsWeighted ? string.Empty : string.Create(culture, $" {row.RHat,7:F3}"));
        }

        text.Append(culture, $"{Chains} chains of {Draws} ")
            .Append(IsWeighted ? string.Create(culture, $"weighted draws, Pareto k {ParetoK:F2}") : "draws")
            .Append(Moves > 0 ? string.Create(culture, $", resampled and moved {Moves} times") : string.Empty)
            .Append(culture, $", {Divergences} divergences")
            .Append(Updates > 0 ? " in the fit" : string.Empty)
            .Append(culture, $", seed {Seed}");

        if (!HasReliableWeights)
        {
            text.AppendLine()
                .Append(culture, $"Pareto k should be no more than {ParetoKThreshold:F2}. A few draws carry too much ")
                .Append("of the weight for these estimates to be reliable. Fit again with all the data.");
        }

        return text.ToString();
    }

    /// <summary>Calculates each tracked variable at each position the sampler kept.</summary>
    internal static Posterior FromChains(
        IReadOnlyList<TrackedVariable> tracked, ChainResult[] chains, ulong seed, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var variables = VariableDraws.Allocate(tracked, chains.Length, chains[0].Positions.Length);

        var options = new ParallelOptions { CancellationToken = cancellationToken };
        Parallel.For(0, chains.Length, options, chain =>
        {
            var evaluator = new GraphEvaluator([.. tracked.Select(static variable => variable.Value)]);
            var positions = chains[chain].Positions;

            for (var draw = 0; draw < positions.Length; draw++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                evaluator.Forward(positions[draw]);

                for (var variable = 0; variable < tracked.Count; variable++)
                {
                    variables[variable].Record(chain, draw, evaluator.Value(variable));
                }
            }
        });

        return new Posterior(
            variables,
            [.. chains.Select(static chain => chain.Statistics)],
            logWeights: null,
            seed,
            updates: 0);
    }

    /// <summary>Rejects log weights that give no draw any weight, or that are infinite or NaN.</summary>
    private static void Check(double[][] logWeights)
    {
        var highest = double.NegativeInfinity;
        var allValid = true;

        foreach (var chain in logWeights)
        {
            foreach (var logWeight in chain)
            {
                // NaN compares as neither higher nor lower, so a maximum alone would pass over it.
                allValid &= logWeight < double.PositiveInfinity;
                highest = Math.Max(highest, logWeight);
            }
        }

        if (!allValid || double.IsNegativeInfinity(highest))
        {
            throw new ArgumentException(
                "At least one draw must have a weight above zero, and no weight can be infinite or NaN.",
                nameof(logWeights));
        }
    }

    /// <summary>
    /// Weights that add up to 1. Subtracting the highest log weight first keeps every exponential in range.
    /// </summary>
    private static double[][] Normalise(double[][] logWeights)
    {
        var highest = logWeights.Max(static chain => TensorPrimitives.Max<double>(chain));
        var weights = logWeights.Select(chain =>
        {
            var result = new double[chain.Length];

            for (var i = 0; i < result.Length; i++)
            {
                result[i] = Math.Exp(chain[i] - highest);
            }

            return result;
        }).ToArray();

        var total = weights.Sum(static chain => TensorPrimitives.Sum<double>(chain));

        foreach (var chain in weights)
        {
            TensorPrimitives.Divide(chain, total, chain);
        }

        return weights;
    }
}

/// <summary>The posterior draws of one scalar or vector.</summary>
public sealed class PosteriorVariable
{
    private readonly double[][]? _weights;

    internal PosteriorVariable(VariableDraws draws, double[][]? weights)
    {
        Name = draws.Name;
        Length = draws.Length;
        Chains = draws.Chains;
        Interval = draws.Interval;
        _weights = weights;

        // Made here, so that an interval that cannot hold waves is found when the draws are loaded.
        Approximation = Interval is null ? null : new Hsgp(Interval.Centre, Interval.HalfWidth, waves: Length);
    }

    /// <summary>The name given in the model.</summary>
    public string Name { get; }

    /// <summary>The number of elements.</summary>
    public int Length { get; }

    /// <summary>The draws: [chain], with the elements of each draw side by side.</summary>
    internal double[][] Chains { get; }

    /// <summary>
    /// Where a curve's sine waves lie, if the elements are the weights of those waves, one for each. Otherwise null.
    /// </summary>
    internal WaveInterval? Interval { get; }

    /// <summary>The waves in <see cref="Interval"/> that the elements weigh, or null if they are not weights.</summary>
    internal Hsgp? Approximation { get; }

    /// <summary>The draws and what describes them, without the weights of the posterior they are part of.</summary>
    internal VariableDraws AsDraws() => new(Name, Length, Chains, Interval);

    /// <summary>The draws of one element, separately for each chain.</summary>
    public IReadOnlyList<double[]> ByChain(int element = 0)
    {
        CheckElement(element);
        return [.. Chains.Select(chain =>
        {
            var draws = new double[chain.Length / Length];
            CopyElement(chain, element, draws);
            return draws;
        })];
    }

    /// <summary>
    /// The draws of one element from all the chains together. If the posterior is weighted, use them with
    /// <see cref="Posterior.Weights"/>.
    /// </summary>
    public double[] Draws(int element = 0)
    {
        CheckElement(element);
        var perChain = Chains[0].Length / Length;
        var result = new double[checked(Chains.Length * perChain)];

        for (var chain = 0; chain < Chains.Length; chain++)
        {
            CopyElement(Chains[chain], element, result.AsSpan(chain * perChain, perChain));
        }

        return result;
    }

    private void CheckElement(int element)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(element);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(element, Length);
    }

    private void CopyElement(double[] chain, int element, Span<double> draws)
    {
        for (var i = 0; i < draws.Length; i++)
        {
            draws[i] = chain[(i * Length) + element];
        }
    }

    /// <summary>Estimates and diagnostics for one element.</summary>
    public ElementSummary Summary(int element = 0)
    {
        var chains = ByChain(element);
        var name = Length == 1 ? Name : $"{Name}[{element}]";
        double[] draws = [.. chains.SelectMany(static chain => chain)];

        if (_weights is null)
        {
            Array.Sort(draws);
            var (sampleMean, sampleVariance) = Statistics.MeanAndVariance(draws);
            var (effectiveSampleSize, rHat) = ChainDiagnostics.Evaluate(chains);

            return new ElementSummary(
                name,
                sampleMean,
                Math.Sqrt(sampleVariance),
                Statistics.Quantile(draws, 0.05),
                Statistics.Quantile(draws, 0.95),
                effectiveSampleSize,
                rHat);
        }

        double[] weights = [.. _weights.SelectMany(static chain => chain)];
        var (mean, variance) = Statistics.WeightedMeanAndVariance(draws, weights);
        Array.Sort(draws, weights);

        return new ElementSummary(
            name,
            mean,
            Math.Sqrt(variance),
            Statistics.WeightedQuantile(draws, weights, 0.05),
            Statistics.WeightedQuantile(draws, weights, 0.95),
            ChainDiagnostics.EffectiveSampleSize(chains, _weights),
            double.NaN);
    }
}

/// <summary>Estimates and diagnostics for one number in a model.</summary>
/// <param name="Name">The variable's name, with an index if it is a vector.</param>
/// <param name="Mean">The posterior mean.</param>
/// <param name="StandardDeviation">The posterior standard deviation.</param>
/// <param name="Lower">The 5% quantile.</param>
/// <param name="Upper">The 95% quantile.</param>
/// <param name="EffectiveSampleSize">
/// The number of independent draws of equal weight that would estimate the mean as precisely. See
/// <see cref="ChainDiagnostics"/>.
/// </param>
/// <param name="RHat">See <see cref="ChainDiagnostics.SplitRHat"/>. It is NaN for weighted draws.</param>
public sealed record ElementSummary(
    string Name,
    double Mean,
    double StandardDeviation,
    double Lower,
    double Upper,
    double EffectiveSampleSize,
    double RHat);
