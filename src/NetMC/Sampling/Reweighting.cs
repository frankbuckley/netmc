namespace NetMC;

/// <summary>A value from an earlier fit that a new model uses, and where the evaluator finds it.</summary>
internal sealed record FittedInput(PosteriorVariable Variable, FittedExpr Value);

/// <summary>A parameter that the fit did not have, drawn from its prior.</summary>
internal sealed record NewParameter(string Name, ParameterExpr Value, Distribution Prior);

/// <summary>Updates the draws of a fit for new parameters and new data, without running NUTS again.</summary>
/// <remarks>
/// <para>
/// This is importance sampling: see Gelman and others (2013), "Bayesian Data Analysis", third edition, section 10.4.
/// The posterior with the new data is the fitted posterior, times the prior of any new parameters, times the
/// probability of the new data. The fit's draws already follow the first of those. Drawing each new parameter from its
/// prior gives the second. Weighting every draw by the probability it gives the new data supplies the third.
/// </para>
/// <para>
/// The result is exact as the number of draws grows. With a fixed number, it is reliable while the new data says
/// little compared with what the draws already cover. Data that rules out most draws leaves a few with nearly all
/// the weight, and the effective sample size shows it. Chopin (2002), https://doi.org/10.1093/biomet/89.3.539,
/// describes how to move the draws when that happens. NetMC does not do that yet, so fit again instead.
/// </para>
/// </remarks>
internal static class Reweighting
{
    public static Posterior Run(
        Posterior fitted,
        IReadOnlyList<FittedInput> inputs,
        IReadOnlyList<NewParameter> parameters,
        Expr logLikelihood,
        bool hasData,
        IReadOnlyList<TrackedVariable> tracked,
        int drawsEach,
        ulong seed,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        // Without new parameters, repeating a draw of the fit would only make copies of it.
        var repeats = parameters.Count == 0 ? 1 : drawsEach;
        var draws = checked(fitted.Draws * repeats);
        var updates = checked(fitted.Updates + 1);

        var values = tracked
            .Select(variable => Enumerable.Range(0, fitted.Chains)
                .Select(_ => new double[checked(draws * variable.Value.Length)])
                .ToArray())
            .ToArray();

        var tasks = new Task<double[]>[fitted.Chains];

        for (var i = 0; i < tasks.Length; i++)
        {
            // Each chain has its own random numbers, so the result does not depend on which thread runs first.
            var chain = i;
            var random = new RandomSource(seed, FirstStream(updates) + (ulong)chain);
            tasks[i] = Task.Run(() => RunChain(chain, random), cancellationToken);
        }

        var logWeights = Task.WhenAll(tasks).GetAwaiter().GetResult();

        if (hasData && fitted.LogWeights is { } previous)
        {
            CombineWeights(previous, logWeights, repeats);
        }

        if (logWeights.All(static chain => chain.All(double.IsNegativeInfinity)))
        {
            throw new InvalidOperationException(
                "The new data is impossible for every draw, so no draw has any weight. Check the data and the model.");
        }

        return new Posterior(
            [.. tracked.Select((variable, i) =>
                new VariableDraws(variable.Name, variable.Value.Length, values[i], variable.Interval))],
            fitted.AllStatistics,
            hasData || fitted.IsWeighted ? logWeights : null,
            seed,
            updates);

        // A fit numbers the random sequences of its chains from zero. Each update numbers its own from a point that
        // no chain of an earlier step can reach. The same seed can then be given to the fit and to every update: a
        // new parameter drawn from numbers that helped to make the fit's draws would not be independent of them.
        static ulong FirstStream(int updates) => (ulong)updates << 32;

        double[] RunChain(int chain, RandomSource random)
        {
            var priorParameters = parameters
                .Select(static parameter => new GraphEvaluator(parameter.Prior.Parameters))
                .ToArray();
            var outputs = new GraphEvaluator([logLikelihood, .. tracked.Select(static variable => variable.Value)]);
            var position = new double[parameters.Sum(static parameter => parameter.Value.Length)];
            var given = new double[inputs.Sum(static input => input.Value.Length)];
            var weightsBefore = fitted.LogWeights?[chain];
            var result = new double[draws];

            for (var draw = 0; draw < fitted.Draws; draw++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // A draw that an earlier update gave no weight counts for nothing, whatever this model makes of it.
                // Its values may give the model no valid parameters, and that is not an error.
                var weightBefore = weightsBefore?[draw] ?? 0;
                var counts = !double.IsNegativeInfinity(weightBefore);

                for (var i = 0; i < inputs.Count; i++)
                {
                    var (variable, value) = inputs[i];
                    variable.Chains[chain].AsSpan(draw * value.Length, value.Length).CopyTo(given.AsSpan(value.Offset));
                }

                for (var repeat = 0; repeat < repeats; repeat++)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    // In the order the model added them, so that a prior can depend on an earlier new parameter.
                    for (var i = 0; i < parameters.Count; i++)
                    {
                        var (name, parameter, prior) = parameters[i];
                        var value = position.AsSpan(parameter.Offset, parameter.Length);
                        priorParameters[i].Forward(position, given);
                        prior.Draw(random, priorParameters[i], value);

                        if (counts && value.ContainsAnyExceptInRange(double.MinValue, double.MaxValue))
                        {
                            throw new InvalidOperationException(
                                $"The prior of '{name}' gave a value that is not a number, at draw {draw} of chain {chain}. "
                                + "Check that the fitted values make valid parameters for it.");
                        }
                    }

                    outputs.Forward(position, given);
                    var logProbability = outputs.Value(0)[0];

                    if (counts && (double.IsNaN(logProbability) || double.IsPositiveInfinity(logProbability)))
                    {
                        throw new InvalidOperationException(
                            $"The probability of the new data is not a number at draw {draw} of chain {chain}. "
                            + "Check that the model gives its distributions valid parameters.");
                    }

                    var index = (draw * repeats) + repeat;
                    result[index] = counts && hasData ? logProbability : weightBefore;

                    for (var variable = 0; variable < tracked.Count; variable++)
                    {
                        var value = outputs.Value(variable + 1);
                        value.CopyTo(values[variable][chain].AsSpan(index * value.Length));
                    }
                }
            }

            return result;
        }
    }

    /// <summary>Multiplies the previous weights by the likelihoods of the new data, in log space.</summary>
    private static void CombineWeights(double[][] previous, double[][] likelihoods, int repeats)
    {
        // Subtract one constant across all chains from each set before adding them. Otherwise a common log
        // likelihood of, say, -1e30 would round away every difference of order one in the previous weights.
        var highestWeight = previous.Max(static chain => chain.Max());
        var highestLikelihood = likelihoods.Max(static chain => chain.Max());

        if (double.IsNegativeInfinity(highestLikelihood))
        {
            return;
        }

        for (var chain = 0; chain < likelihoods.Length; chain++)
        {
            var values = likelihoods[chain];
            for (var i = 0; i < values.Length; i++)
            {
                values[i] = (values[i] - highestLikelihood) + (previous[chain][i / repeats] - highestWeight);
            }
        }
    }
}
