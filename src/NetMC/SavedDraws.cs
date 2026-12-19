using System.Diagnostics.CodeAnalysis;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace NetMC;

/// <summary>The draws of one variable.</summary>
/// <param name="Name">The name given in the model.</param>
/// <param name="Length">The number of elements.</param>
/// <param name="Chains">The draws: [chain], with the elements of each draw side by side.</param>
/// <param name="Interval">
/// Where a curve's sine waves lie, if the elements are the weights of those waves, one for each. Otherwise null.
/// </param>
internal sealed record VariableDraws(string Name, int Length, double[][] Chains, WaveInterval? Interval = null)
{
    /// <summary>Both sampling and updating store the elements of a draw side by side in each chain.</summary>
    public static VariableDraws[] Allocate(IReadOnlyList<TrackedVariable> tracked, int chains, int draws) =>
        [.. tracked.Select(variable => new VariableDraws(
            variable.Name,
            variable.Value.Length,
            [.. Enumerable.Range(0, chains).Select(_ => new double[checked(draws * variable.Value.Length)])],
            variable.Interval))];

    public void Record(int chain, int draw, ReadOnlySpan<double> value) =>
        value.CopyTo(Chains[chain].AsSpan(draw * Length, Length));
}

/// <summary>
/// The interval at whose ends the sine waves of a Gaussian process curve are zero: see <see cref="Hsgp"/>. The draws
/// keep it with the weights of the waves, because the weights describe a curve only together with it.
/// </summary>
/// <remarks>
/// A file must give both numbers. One that is missing would otherwise read as 0, and a centre of 0 puts the curve
/// somewhere else without any error.
/// </remarks>
/// <param name="Centre">The middle of the interval.</param>
/// <param name="HalfWidth">The distance from the middle to each end.</param>
internal sealed record WaveInterval(
    [property: JsonRequired] double Centre,
    [property: JsonRequired] double HalfWidth);

/// <summary>What the sampler did to make each draw of one chain, with an array for each statistic.</summary>
internal sealed record SavedStatistics(
    double[] LogDensity,
    double[] AcceptanceProbability,
    double[] StepSize,
    int[] TreeDepth,
    int[] LeapfrogSteps,
    bool[] Diverged);

/// <summary>A posterior as a file holds it.</summary>
internal sealed class SavedDraws
{
    // Raise this when a change would mislead an older reader.
    private const int CurrentFormat = 1;

    // Report an unknown version even if its layout omits fields required by this one.
    [JsonRequired]
    public int Format
    {
        get;
        set
        {
            if (value != CurrentFormat)
            {
                throw new InvalidDataException(
                    $"The draws were saved in format {value}. This version of NetMC reads format {CurrentFormat}.");
            }

            field = value;
        }
    } = CurrentFormat;

    [JsonRequired]
    public ulong Seed { get; set; }

    // A missing update count would restart the sequence of random numbers.
    [JsonRequired]
    public int Updates { get; set; }

    public VariableDraws[] Variables { get; set; } = [];

    public SavedStatistics[] Statistics { get; set; } = [];

    // Only an explicit null means that every draw counts equally.
    [JsonRequired]
    public double[][]? LogWeights { get; set; }

    // Files from before moves existed have none, and an older reader can ignore them: the draws are the same.
    public int Moves { get; set; }

    public static void Write(Posterior posterior, Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        var saved = new SavedDraws
        {
            Seed = posterior.Seed,
            Updates = posterior.Updates,
            Variables = [.. posterior.Variables.Select(static variable => variable.AsDraws())],
            Statistics = [.. posterior.AllStatistics.Select(static chain => new SavedStatistics(
                [.. chain.Select(static draw => draw.LogDensity)],
                [.. chain.Select(static draw => draw.AcceptanceProbability)],
                [.. chain.Select(static draw => draw.StepSize)],
                [.. chain.Select(static draw => draw.TreeDepth)],
                [.. chain.Select(static draw => draw.LeapfrogSteps)],
                [.. chain.Select(static draw => draw.Diverged)]))],
            LogWeights = posterior.LogWeights,
            Moves = posterior.Moves,
        };

        JsonSerializer.Serialize(stream, saved, SavedDrawsContext.Default.SavedDraws);
    }

    public static Posterior Read(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        SavedDraws? saved;

        try
        {
            saved = JsonSerializer.Deserialize(stream, SavedDrawsContext.Default.SavedDraws);
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException("The draws are not in the JSON layout that NetMC saves.", exception);
        }

        if (saved is null)
        {
            throw new InvalidDataException("The file holds no draws.");
        }

        return saved.ToPosterior();
    }

    /// <summary>Checks that the arrays fit together, because a file can come from anywhere.</summary>
    private Posterior ToPosterior()
    {
        Require(Variables is { Length: > 0 } && Statistics is { Length: > 0 }, "they have no variables or no chains");
        Require(Updates >= 0, "the number of updates is below zero");
        Require(Moves >= 0 && (Moves == 0 || (Updates > 0 && LogWeights is null)), "the number of moves is invalid");
        var chains = Statistics.Length;
        var draws = 0;

        foreach (var variable in Variables)
        {
            Require(
                variable is { Length: > 0, Chains: not null } && variable.Chains.Length == chains
                    && !string.IsNullOrWhiteSpace(variable.Name),
                "a variable has no name, no elements or the wrong number of chains");

            // Variable names appear verbatim in diagnostic tables and error messages.
            Require(!variable.Name.Any(char.IsControl), "a variable name contains control characters");

            if (draws == 0)
            {
                draws = (variable.Chains[0]?.Length ?? 0) / variable.Length;
            }

            // In 64 bits, because a length from the file can make a 32-bit product wrap round to the expected value.
            var values = (long)draws * variable.Length;

            Require(
                draws > 0 && variable.Chains.All(chain => chain?.Length == values),
                $"the chains of '{variable.Name}' do not all have the same number of draws");
        }

        Require(
            Variables.DistinctBy(static variable => variable.Name).Count() == Variables.Length,
            "two variables have the same name");

        Require(
            LogWeights is null || (LogWeights.Length == chains && LogWeights.All(chain => chain?.Length == draws)),
            "the weights do not match the draws");

        // An update may repeat each fitted draw, but keeps the original sampler statistics.
        var fittedDraws = Statistics[0]?.LogDensity?.Length ?? 0;
        Require(fittedDraws > 0 && (Updates == 0 ? draws == fittedDraws : draws % fittedDraws == 0),
            "the number of draws does not match the fit");

        var statistics = Statistics.Select(chain =>
        {
            Require(
                chain is
                {
                    LogDensity: not null,
                    AcceptanceProbability: not null,
                    StepSize: not null,
                    TreeDepth: not null,
                    LeapfrogSteps: not null,
                    Diverged: not null,
                },
                "a chain has no statistics");

            var count = chain.LogDensity.Length;

            Require(
                count == fittedDraws && chain.AcceptanceProbability.Length == count && chain.StepSize.Length == count
                    && chain.TreeDepth.Length == count && chain.LeapfrogSteps.Length == count
                    && chain.Diverged.Length == count,
                "a chain's statistics have different lengths");

            Require(
                chain.LogDensity.All(double.IsFinite)
                    && chain.AcceptanceProbability.All(static probability => probability is >= 0 and <= 1)
                    && chain.StepSize.All(static step => step > 0 && double.IsFinite(step))
                    && chain.TreeDepth.All(static depth => depth is >= 0 and <= 31)
                    && chain.LeapfrogSteps.All(static steps => steps > 0),
                "a chain has invalid sampler statistics");

            return Enumerable.Range(0, count).Select(i => new DrawStatistics(
                chain.LogDensity[i],
                chain.AcceptanceProbability[i],
                chain.StepSize[i],
                chain.TreeDepth[i],
                chain.LeapfrogSteps[i],
                chain.Diverged[i])).ToArray();
        }).ToArray();

        try
        {
            return new Posterior(Variables, statistics, LogWeights, Seed, Updates, Moves);
        }
        catch (ArgumentException exception)
        {
            throw new InvalidDataException($"The saved draws cannot be used: {exception.Message}", exception);
        }
    }

    private static void Require([DoesNotReturnIf(false)] bool condition, string problem)
    {
        if (!condition)
        {
            throw new InvalidDataException($"The saved draws cannot be used: {problem}.");
        }
    }
}

// Infinite numbers have no JSON form, so they are written as the strings "Infinity" and "-Infinity". A draw to which
// an update gave no weight has a log weight of -Infinity.
[JsonSourceGenerationOptions(
    AllowDuplicateProperties = false,
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals)]
[JsonSerializable(typeof(SavedDraws))]
internal sealed partial class SavedDrawsContext : JsonSerializerContext;
