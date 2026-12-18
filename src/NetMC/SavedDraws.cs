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
internal sealed record VariableDraws(string Name, int Length, double[][] Chains, WaveInterval? Interval = null);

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
/// <param name="Format">The version of this layout. Raise it when a change would mislead an older reader.</param>
/// <param name="Seed">See <see cref="Posterior.Seed"/>.</param>
/// <param name="Updates">See <see cref="Posterior.Updates"/>.</param>
/// <param name="Variables">The draws of each variable.</param>
/// <param name="Statistics">The sampler's statistics for each chain.</param>
/// <param name="LogWeights">The log of each draw's weight, for each chain, or null if all weigh the same.</param>
internal sealed record SavedDraws(
    int Format,
    ulong Seed,
    int Updates,
    VariableDraws[] Variables,
    SavedStatistics[] Statistics,
    double[][]? LogWeights)
{
    private const int CurrentFormat = 1;

    public static void Write(Posterior posterior, Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        var saved = new SavedDraws(
            CurrentFormat,
            posterior.Seed,
            posterior.Updates,
            [.. posterior.Variables.Select(static variable => variable.AsDraws())],
            [.. posterior.AllStatistics.Select(static chain => new SavedStatistics(
                [.. chain.Select(static draw => draw.LogDensity)],
                [.. chain.Select(static draw => draw.AcceptanceProbability)],
                [.. chain.Select(static draw => draw.StepSize)],
                [.. chain.Select(static draw => draw.TreeDepth)],
                [.. chain.Select(static draw => draw.LeapfrogSteps)],
                [.. chain.Select(static draw => draw.Diverged)]))],
            posterior.LogWeights);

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

        if (saved.Format != CurrentFormat)
        {
            throw new InvalidDataException(
                $"The draws were saved in format {saved.Format}. This version of NetMC reads format {CurrentFormat}.");
        }

        return saved.ToPosterior();
    }

    /// <summary>Checks that the arrays fit together, because a file can come from anywhere.</summary>
    private Posterior ToPosterior()
    {
        Require(Variables is { Length: > 0 } && Statistics is { Length: > 0 }, "they have no variables or no chains");
        Require(Updates >= 0, "the number of updates is below zero");
        var chains = Statistics.Length;
        var draws = 0;

        foreach (var variable in Variables)
        {
            Require(
                variable is { Name.Length: > 0, Length: > 0, Chains.Length: > 0 } && variable.Chains.Length == chains,
                "a variable has no name, no elements or the wrong number of chains");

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

        var statistics = Statistics.Select(static chain =>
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
                chain.AcceptanceProbability.Length == count && chain.StepSize.Length == count
                    && chain.TreeDepth.Length == count && chain.LeapfrogSteps.Length == count
                    && chain.Diverged.Length == count,
                "a chain's statistics have different lengths");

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
            return new Posterior(Variables, statistics, LogWeights, Seed, Updates);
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
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals)]
[JsonSerializable(typeof(SavedDraws))]
internal sealed partial class SavedDrawsContext : JsonSerializerContext;
