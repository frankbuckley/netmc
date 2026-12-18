using System.Numerics.Tensors;

namespace NetMC;

/// <summary>
/// Rescues an update whose weights are too uneven. It resamples the draws in proportion to their weights, then moves
/// each one with Markov chain steps that leave the updated posterior unchanged.
/// </summary>
/// <remarks>
/// <para>
/// This is resample-move: Gilks and Berzuini (2001), https://doi.org/10.1111/1467-9868.00280, and Chopin (2002),
/// https://doi.org/10.1093/biomet/89.3.539. Resampling copies the draws that carry the weight and drops the rest, so
/// that every draw counts the same. Copies of one draw say no more than the draw itself. Moving each copy with a Markov
/// chain that leaves the posterior unchanged spreads them out again.
/// </para>
/// <para>
/// Chopin moves every parameter, which needs the density of the fitted model and all its data. An update has only the
/// fit's draws, so its posterior is a draw of the fit, chosen in proportion to its weight, times the prior of the new
/// parameters and the likelihood of the new data. Each move changes the two parts in turn, and each change leaves that
/// posterior unchanged:
/// </para>
/// <list type="number">
/// <item>NUTS moves the new parameters, holding the fitted values of the draw fixed.</item>
/// <item>
/// Metropolis–Hastings proposes another of the fit's draws, chosen in proportion to its weight, for the fitted values.
/// Proposed in proportion to the fit, a draw is accepted with a probability that depends only on the new prior and the
/// new data. This is an independence sampler: see Tierney (1994), https://doi.org/10.1214/aos/1176325750.
/// </item>
/// </list>
/// <para>
/// The second move can choose only among the fit's draws. If the new data favours fitted values that the fit never
/// drew, the moved draws stay clumped on a few of them. Their effective sample size and R-hat show it, and the answer
/// is to fit again with all the data.
/// </para>
/// <para>
/// Moving the two parts in turn is slow when the new data ties them together. Suppose a new group's rate is
/// sigmoid(average + spread * deviation), with a new deviation. Once the data fix the rate, a deviation allows only
/// the fitted values on one line, and those values allow only that deviation. Written as sigmoid(logit), with a new
/// logit of Normal(average, spread), the data fix the logit alone, and the fitted values can still move. This is the
/// centred form, which suits strong data: see Papaspiliopoulos, Roberts and Sköld (2007),
/// https://doi.org/10.1214/088342307000000014. The non-centred form suits weak data, and needs no moves.
/// </para>
/// </remarks>
internal static class ResampleMove
{
    /// <summary>How many times a trajectory can double in length, as when fitting.</summary>
    private const int MaxTreeDepth = 10;

    /// <summary>
    /// How many other draws of the fit each move proposes, one after another. A proposal costs one evaluation of the
    /// model without a gradient, much less than NUTS. One proposal is often rejected, five are seldom all rejected.
    /// </summary>
    private const int FittedProposals = 5;

    /// <summary>
    /// Resamples and moves the draws of an update.
    /// </summary>
    /// <param name="fitted">The draws that the update started from.</param>
    /// <param name="update">What the update model adds to them.</param>
    /// <param name="logWeights">The log weight of each draw of the update, before smoothing.</param>
    /// <param name="positions">The new parameters of each draw, side by side, on the unbounded scale of NUTS.</param>
    /// <param name="randoms">The random numbers of each chain, after the update drew its new parameters.</param>
    /// <param name="repeats">How many draws of the update share each draw of the fit.</param>
    /// <param name="moves">How many times to move each draw.</param>
    /// <param name="seed">The seed of the update.</param>
    /// <param name="updates">How many updates lie between the result and the fit.</param>
    /// <param name="cancellationToken">Stops the moves early.</param>
    /// <returns>Draws that count the same, or null if a chain has no draw with any weight.</returns>
    public static Posterior? Run(
        Posterior fitted,
        UpdateDefinition update,
        double[][] logWeights,
        double[][] positions,
        RandomSource[] randoms,
        int repeats,
        int moves,
        ulong seed,
        int updates,
        CancellationToken cancellationToken)
    {
        var chains = logWeights.Length;
        var draws = logWeights[0].Length;
        var dimension = update.Dimension;
        var target = update.LogPrior + update.LogLikelihood;
        var states = new ChainState[chains];

        // The new parameters of each resampled draw, which the moves change in place.
        var moved = new double[chains][];

        for (var chain = 0; chain < chains; chain++)
        {
            // Each chain is resampled on its own, so that the chains stay independent and R-hat can compare them.
            var copied = Systematic(logWeights[chain], randoms[chain]);

            if (copied is null)
            {
                return null;
            }

            // An earlier update leaves some weight in the chain, or the new weights could not be above zero.
            var proposal = Cumulative(fitted.LogWeights?[chain], fitted.Draws)!;
            var fittedDraws = new int[draws];
            moved[chain] = new double[checked(draws * dimension)];

            for (var i = 0; i < draws; i++)
            {
                fittedDraws[i] = copied[i] / repeats;
                positions[chain].AsSpan(copied[i] * dimension, dimension).CopyTo(moved[chain].AsSpan(i * dimension));
            }

            states[chain] = new ChainState(
                chain, update, target, fittedDraws, moved[chain], proposal, randoms[chain], cancellationToken);
        }

        // The scale of each new parameter comes first from the weighted draws before resampling.
        var inverseMass = InverseMass(logWeights, positions, dimension);

        // Every resampled draw counts the same: its log weight is 0.
        double[][] equal = [.. Enumerable.Range(0, chains).Select(_ => new double[draws])];

        // Each round of moves learns the scale of each new parameter from all the draws after the round before. A
        // round leaves the posterior unchanged whatever its settings, so this is safe: see Fearnhead and Taylor (2013),
        // https://doi.org/10.1214/13-BA814.
        for (var round = 0; round < moves; round++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var tasks = states.Select(state => Task.Run(() => state.Move(inverseMass), cancellationToken));
            Task.WhenAll(tasks).GetAwaiter().GetResult();
            inverseMass = InverseMass(equal, moved, dimension);
        }

        var variables = VariableDraws.Allocate(update.Tracked, chains, draws);
        Parallel.For(
            0,
            chains,
            new ParallelOptions { CancellationToken = cancellationToken },
            chain => states[chain].Record(variables));

        return new Posterior(variables, fitted.AllStatistics, logWeights: null, seed, updates, moves);
    }

    /// <summary>
    /// Copies draws in proportion to their weights. One random number u places n evenly spaced points at (u + k) / n of
    /// the way along the total weight, and a draw is copied once for each point that lands in its share.
    /// </summary>
    /// <remarks>
    /// This is systematic resampling: Kitagawa (1996), https://doi.org/10.1080/10618600.1996.10474692. A draw is
    /// copied either the whole number of times just below or just above its expected number, never more or fewer. The
    /// copies stay in the order of the draws.
    /// </remarks>
    /// <returns>For each new draw, the index of the draw it copies. Null if no draw has any weight.</returns>
    internal static int[]? Systematic(double[] logWeights, RandomSource random)
    {
        if (Cumulative(logWeights, logWeights.Length) is not { } cumulative)
        {
            return null;
        }

        var count = logWeights.Length;
        var start = random.NextDouble();
        var result = new int[count];
        var source = 0;

        for (var k = 0; k < count; k++)
        {
            // Rounding must not carry the last point to the very end, past the last draw with weight.
            var point = Math.Min((start + k) / count * cumulative[^1], Math.BitDecrement(cumulative[^1]));

            while (cumulative[source] <= point)
            {
                source++;
            }

            result[k] = source;
        }

        return result;
    }

    /// <summary>
    /// The running total of the weights, or of equal weights if there are none. A draw without weight adds nothing,
    /// so no point can land in its share. Null if no draw has any weight.
    /// </summary>
    private static double[]? Cumulative(double[]? logWeights, int count)
    {
        var cumulative = new double[count];
        var total = 0.0;
        var highest = logWeights is null ? 0 : TensorPrimitives.Max<double>(logWeights);

        if (double.IsNegativeInfinity(highest))
        {
            return null;
        }

        for (var i = 0; i < count; i++)
        {
            total += logWeights is null ? 1 : Math.Exp(logWeights[i] - highest);
            cumulative[i] = total;
        }

        return cumulative;
    }

    /// <summary>The draw in whose share of a running total a random point lands.</summary>
    private static int Choose(double[] cumulative, RandomSource random)
    {
        var point = Math.Min(random.NextDouble() * cumulative[^1], Math.BitDecrement(cumulative[^1]));
        var low = 0;
        var high = cumulative.Length - 1;

        // The first total above the point, by bisection.
        while (low < high)
        {
            var middle = low + ((high - low) / 2);

            if (cumulative[middle] > point)
            {
                high = middle;
            }
            else
            {
                low = middle + 1;
            }
        }

        return low;
    }

    /// <summary>
    /// The inverse of a diagonal mass matrix for NUTS: an estimate of each new parameter's posterior variance, from
    /// weighted draws.
    /// </summary>
    /// <remarks>
    /// Before the first move, a few draws carry the weight and the estimate is poor. As Stan pulls its estimate towards
    /// a small value when it has few draws, this pulls it towards the variance of all the draws, which came from the
    /// prior and so are never too narrow. The weighted draws count for their effective number: the square of the total
    /// weight over the total of the squared weights. After a move, every draw counts the same and the pull is slight.
    /// </remarks>
    private static double[] InverseMass(double[][] logWeights, double[][] positions, int dimension)
    {
        var highest = logWeights.Max(static chain => TensorPrimitives.Max<double>(chain));
        var result = new double[dimension];

        for (var element = 0; element < dimension; element++)
        {
            var weighted = new VarianceEstimate();
            var all = new VarianceEstimate();

            for (var chain = 0; chain < logWeights.Length; chain++)
            {
                for (var i = 0; i < logWeights[chain].Length; i++)
                {
                    var value = positions[chain][(i * dimension) + element];

                    // A value at the edge of what a parameter allows is infinite on the unbounded scale.
                    if (double.IsFinite(value))
                    {
                        all.Add(value, 1);
                        weighted.Add(value, Math.Exp(logWeights[chain][i] - highest));
                    }
                }
            }

            var count = weighted.EffectiveCount;
            var prior = all.Variance is > 0 and < double.PositiveInfinity ? all.Variance : 1;
            var posterior = weighted.Variance is >= 0 and < double.PositiveInfinity ? weighted.Variance : prior;
            result[element] = ((count * posterior) + (5 * prior)) / (count + 5);
        }

        return result;
    }

    /// <summary>
    /// A weighted mean and variance, kept up to date one value at a time: West (1979),
    /// https://doi.org/10.1145/359146.359153.
    /// </summary>
    private struct VarianceEstimate
    {
        private double _total;
        private double _totalOfSquares;
        private double _mean;
        private double _sumOfSquares;

        /// <summary>The average squared distance from the mean, weighted.</summary>
        public readonly double Variance => _sumOfSquares / _total;

        /// <summary>How many equal draws the weights are worth.</summary>
        public readonly double EffectiveCount => _total > 0 ? _total * _total / _totalOfSquares : 0;

        public void Add(double value, double weight)
        {
            if (!(weight > 0))
            {
                return;
            }

            _total += weight;
            _totalOfSquares += weight * weight;
            var difference = value - _mean;
            _mean += weight / _total * difference;
            _sumOfSquares += weight * difference * (value - _mean);
        }
    }

    /// <summary>The draws of one chain while they are moved.</summary>
    private sealed class ChainState
    {
        private readonly int _chain;
        private readonly UpdateDefinition _update;
        private readonly int[] _fittedDraws;
        private readonly double[] _positions;
        private readonly double[] _proposal;
        private readonly RandomSource _random;
        private readonly ConditionalLogDensity _density;
        private readonly Nuts _nuts;
        private readonly CancellationToken _cancellationToken;

        /// <param name="chain">The chain of the fit that the draws come from.</param>
        /// <param name="update">What the update model adds to the fit.</param>
        /// <param name="target">The log density of the new parameters and data, given the fitted values.</param>
        /// <param name="fittedDraws">For each draw, the draw of the fit whose fitted values it uses.</param>
        /// <param name="positions">For each draw, the new parameters on the unbounded scale of NUTS.</param>
        /// <param name="proposal">The running total of the weights of the fit's draws in this chain.</param>
        /// <param name="random">The chain's random numbers.</param>
        /// <param name="cancellationToken">Stops the moves early.</param>
        public ChainState(
            int chain,
            UpdateDefinition update,
            Expr target,
            int[] fittedDraws,
            double[] positions,
            double[] proposal,
            RandomSource random,
            CancellationToken cancellationToken)
        {
            _chain = chain;
            _update = update;
            _fittedDraws = fittedDraws;
            _positions = positions;
            _proposal = proposal;
            _random = random;
            _cancellationToken = cancellationToken;
            _density = new ConditionalLogDensity(target, update.Dimension, update.FittedLength);
            _nuts = new Nuts(_density, random, MaxTreeDepth, cancellationToken);

            // A value drawn at the very edge of what a parameter allows, such as a probability of exactly 0, is
            // infinite on the unbounded scale. Start it just inside, where NUTS can move it: exp(-700) is about 1e-304.
            foreach (ref var value in _positions.AsSpan())
            {
                if (double.IsInfinity(value))
                {
                    value = Math.CopySign(700, value);
                }
            }
        }

        /// <summary>Moves every draw once.</summary>
        /// <param name="inverseMass">The scale of each new parameter, as NUTS uses it.</param>
        public void Move(double[] inverseMass)
        {
            var dimension = _update.Dimension;

            // A new scale needs a new step size. As Stan does after it changes the scale during warm-up, double or
            // halve the last one until one step is accepted with a probability near 0.8, here at the chain's first
            // draw.
            _nuts.InverseMass = inverseMass;
            _update.CopyFitted(_chain, _fittedDraws[0], _density.Given);
            _nuts.StepSize = _nuts.FindReasonableStepSize(_nuts.PointAt(_positions[..dimension]));

            for (var i = 0; i < _fittedDraws.Length; i++)
            {
                _cancellationToken.ThrowIfCancellationRequested();
                var position = _positions.AsSpan(i * dimension, dimension);

                // NUTS moves the new parameters, with the fitted values held fixed.
                _update.CopyFitted(_chain, _fittedDraws[i], _density.Given);
                var (point, _) = _nuts.Next(_nuts.PointAt([.. position]));

                // Metropolis–Hastings proposes the fitted values of other draws of the fit. NaN is never accepted.
                var current = point.LogDensity;

                for (var proposal = 0; proposal < FittedProposals; proposal++)
                {
                    var proposed = Choose(_proposal, _random);
                    _update.CopyFitted(_chain, proposed, _density.Given);
                    var logDensity = _density.LogDensityAt(point.Position);

                    if (Math.Log(_random.NextDouble()) < logDensity - current)
                    {
                        _fittedDraws[i] = proposed;
                        current = logDensity;
                    }
                }

                point.Position.CopyTo(position);
            }
        }

        /// <summary>
        /// Calculates what the update model records at each draw, in the order of the fit's draws that they use.
        /// </summary>
        /// <remarks>
        /// The moves leave the draws in no particular order. Neighbouring draws of the fit are alike, and draws that
        /// use them can say no more than the fit does. In the fit's order the effective sample size allows for that,
        /// as it does for weighted draws, which keep the fit's order. Draws that use the same draw of the fit keep the
        /// order they had.
        /// </remarks>
        public void Record(VariableDraws[] variables)
        {
            var outputs = new GraphEvaluator([.. _update.Tracked.Select(static variable => variable.Value)]);
            var dimension = _update.Dimension;
            var given = new double[_update.FittedLength];
            var order = Enumerable.Range(0, _fittedDraws.Length).OrderBy(i => _fittedDraws[i]).ToArray();

            for (var k = 0; k < order.Length; k++)
            {
                _cancellationToken.ThrowIfCancellationRequested();
                var i = order[k];
                _update.CopyFitted(_chain, _fittedDraws[i], given);
                outputs.Forward(_positions.AsSpan(i * dimension, dimension), given);

                for (var variable = 0; variable < variables.Length; variable++)
                {
                    variables[variable].Record(_chain, k, outputs.Value(variable));
                }
            }
        }
    }

    /// <summary>
    /// The log density of the new parameters on the unbounded scale of NUTS, given the fitted values of one draw:
    /// their prior times the likelihood of the new data.
    /// </summary>
    private sealed class ConditionalLogDensity(Expr target, int dimension, int fittedLength) : ILogDensity
    {
        private readonly GraphEvaluator _evaluator = new(target);

        /// <summary>The fitted values of the draw. Set them before evaluating.</summary>
        public double[] Given { get; } = new double[fittedLength];

        public int Dimension => dimension;

        public double Evaluate(ReadOnlySpan<double> position, Span<double> gradient)
        {
            _evaluator.Forward(position, Given);
            _evaluator.Backward(gradient);
            return _evaluator.Value(0)[0];
        }

        /// <summary>The log density alone, without its gradient.</summary>
        public double LogDensityAt(ReadOnlySpan<double> position)
        {
            _evaluator.Forward(position, Given);
            return _evaluator.Value(0)[0];
        }
    }
}
