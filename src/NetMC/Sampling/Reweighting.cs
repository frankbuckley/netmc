namespace NetMC;

/// <summary>A value from an earlier fit that a new model uses, and where the evaluator finds it.</summary>
internal sealed record FittedInput(PosteriorVariable Variable, FittedExpr Value);

/// <summary>A parameter that the fit did not have, drawn from its prior.</summary>
/// <param name="Name">The name given in the model.</param>
/// <param name="Value">The parameter on the unbounded scale of NUTS.</param>
/// <param name="Prior">The distribution it is drawn from.</param>
internal sealed record NewParameter(string Name, ParameterExpr Value, Distribution Prior);

/// <summary>What a model created from a fit adds to it.</summary>
/// <param name="Inputs">The fitted values it uses.</param>
/// <param name="Parameters">The new parameters, in the order the model added them.</param>
/// <param name="LogPrior">
/// The log prior density of the new parameters given the fitted values, with the log Jacobian of their unbounded
/// scale.
/// </param>
/// <param name="LogLikelihood">The log likelihood of the new data.</param>
/// <param name="HasData">Whether the model observes anything.</param>
/// <param name="Tracked">What to record for each draw.</param>
internal sealed record UpdateDefinition(
    IReadOnlyList<FittedInput> Inputs,
    IReadOnlyList<NewParameter> Parameters,
    Expr LogPrior,
    Expr LogLikelihood,
    bool HasData,
    IReadOnlyList<TrackedVariable> Tracked)
{
    /// <summary>The number of elements in all the new parameters together.</summary>
    public int Dimension => Parameters.Sum(static parameter => parameter.Value.Length);

    /// <summary>The number of elements in all the fitted values together.</summary>
    public int FittedLength => Inputs.Sum(static input => input.Value.Length);

    /// <summary>Copies the fitted values of one draw of the fit to where an evaluator finds them.</summary>
    public void CopyFitted(int chain, int draw, Span<double> given)
    {
        foreach (var (variable, value) in Inputs)
        {
            variable.Chains[chain].AsSpan(draw * value.Length, value.Length).CopyTo(given[value.Offset..]);
        }
    }
}

/// <summary>Updates the draws of a fit for new parameters and new data, without running NUTS again.</summary>
/// <remarks>
/// <para>
/// This is importance sampling: see Gelman and others (2013), "Bayesian Data Analysis", third edition, section 10.4.
/// The posterior with the new data is the fitted posterior, times the prior of any new parameters, times the
/// probability of the new data. The fit's draws already follow the first of those. Drawing each new parameter from its
/// prior gives the second. Weighting every draw by the probability it gives the new data supplies the third.
/// </para>
/// <para>
/// The fit must cover the values that the new data favours. Otherwise a few draws carry nearly all the weight. The
/// posterior smooths the largest weights, and its Pareto k says when they are too uneven to trust: see
/// <see cref="ParetoSmoothing"/>. Then, if there are new parameters, <see cref="ResampleMove"/> resamples the draws
/// and moves them.
/// </para>
/// </remarks>
internal static class Reweighting
{
    public static Posterior Run(
        Posterior fitted,
        UpdateDefinition update,
        int drawsEach,
        int moves,
        ulong seed,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        // Without new parameters, repeating a draw of the fit would only make copies of it.
        var parameters = update.Parameters;
        var repeats = parameters.Count == 0 ? 1 : drawsEach;
        var draws = checked(fitted.Draws * repeats);
        var updates = checked(fitted.Updates + 1);
        var dimension = update.Dimension;

        var variables = VariableDraws.Allocate(update.Tracked, fitted.Chains, draws);
        var randoms = new RandomSource[fitted.Chains];
        var positions = new double[fitted.Chains][];
        var tasks = new Task<double[]>[fitted.Chains];

        for (var i = 0; i < tasks.Length; i++)
        {
            // Each chain has its own random numbers, so the result does not depend on which thread runs first.
            var chain = i;
            randoms[i] = new RandomSource(seed, FirstStream(updates) + (ulong)chain);
            positions[i] = new double[checked(draws * dimension)];
            tasks[i] = Task.Run(() => RunChain(chain, randoms[chain], positions[chain]), cancellationToken);
        }

        var logWeights = Task.WhenAll(tasks).GetAwaiter().GetResult();

        if (update.HasData && fitted.LogWeights is { } previous)
        {
            CombineWeights(previous, logWeights, repeats);
        }

        if (logWeights.All(static chain => chain.All(double.IsNegativeInfinity)))
        {
            throw new InvalidOperationException(
                "The new data is impossible for every draw, so no draw has any weight. Check the data and the model.");
        }

        var weighted = new Posterior(
            variables,
            fitted.AllStatistics,
            update.HasData || fitted.IsWeighted ? logWeights : null,
            seed,
            updates);

        // Moving the draws needs new parameters to move. Without new data there is nothing it could improve.
        if (weighted.HasReliableWeights || moves == 0 || parameters.Count == 0 || !update.HasData)
        {
            return weighted;
        }

        var moved = ResampleMove.Run(
            fitted, update, logWeights, positions, randoms, repeats, moves, seed, updates, cancellationToken);
        return moved ?? weighted;

        // A fit numbers the random sequences of its chains from zero. Each update numbers its own from a point that
        // no chain of an earlier step can reach. The same seed can then be given to the fit and to every update: a
        // new parameter can depend on fitted values, but needs independent random numbers.
        static ulong FirstStream(int updates) => (ulong)updates << 32;

        double[] RunChain(int chain, RandomSource random, double[] chainPositions)
        {
            var priorParameters = parameters
                .Select(static parameter => new GraphEvaluator(parameter.Prior.Parameters))
                .ToArray();
            var outputs = new GraphEvaluator(
                [update.LogLikelihood, .. update.Tracked.Select(static variable => variable.Value)]);
            var position = new double[dimension];
            var given = new double[update.FittedLength];
            var weightsBefore = fitted.LogWeights?[chain];
            var result = new double[draws];

            for (var draw = 0; draw < fitted.Draws; draw++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // A draw that an earlier update gave no weight counts for nothing, whatever this model makes of it.
                // Its values may give the model no valid parameters, and that is not an error.
                var weightBefore = weightsBefore?[draw] ?? 0;
                var counts = !double.IsNegativeInfinity(weightBefore);
                update.CopyFitted(chain, draw, given);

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

                        // The model holds each parameter on the unbounded scale of NUTS.
                        foreach (ref var element in value)
                        {
                            element = Transform.Unconstrain(element, prior.Support);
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
                    result[index] = counts && update.HasData ? logProbability : weightBefore;
                    position.CopyTo(chainPositions.AsSpan(index * dimension, dimension));

                    for (var variable = 0; variable < update.Tracked.Count; variable++)
                    {
                        variables[variable].Record(chain, index, outputs.Value(variable + 1));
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
