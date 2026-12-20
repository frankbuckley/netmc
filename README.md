# netmc

NetMC is a personal project for learning how Markov chain Monte Carlo (MCMC) works. You describe a Bayesian model
in C#, and NetMC draws from its posterior with the No-U-Turn Sampler (NUTS). The style follows
[PyMC](https://www.pymc.io).

> [!NOTE]
> This is an early experiment. Its API will change, and it supports only a few distributions.

## Example

This model estimates a success rate for each of eight groups, and learns how much the groups vary.
[samples/QuickStart](samples/QuickStart/Program.cs) explains each choice.

```csharp
using NetMC;
using static NetMC.Functions;

int[] trials = [12, 45, 8, 110, 30, 22, 64, 5];
int[] successes = [3, 21, 1, 62, 9, 14, 25, 4];

var model = new Model();
var group = new Dimension("group", trials.Length);

var average = model.Normal("average", 0, 1.5);
var spread = model.HalfNormal("spread", 1);
var deviation = model.Normal("deviation", 0, 1, group);
var rate = model.Deterministic("rate", Sigmoid(average + (spread * deviation)));

model.Binomial("successes", trials, rate, observed: successes);

var posterior = model.Sample(draws: 1000, tune: 1000, chains: 4, targetAccept: 0.95, seed: 1);
Console.WriteLine(posterior);
```

It prints a row for each quantity, with its mean, standard deviation, 5% and 95% quantiles, effective sample size and
R-hat.

[samples/GrowthCurve](samples/GrowthCurve/Program.cs) is a larger model. It uses a Gaussian process to estimate how
test scores grow with age.

## Updating without fitting again

Suppose a ninth group reports 3 successes in 20 trials. A second model takes `average` and `spread` from the draws of
the fit, and adds only what is new:

```csharp
var ninth = new Model(posterior);
var itsDeviation = ninth.Normal("deviation", 0, 1);
var itsRate = ninth.Deterministic(
    "rate", Sigmoid(ninth.Fitted("average") + (ninth.Fitted("spread") * itsDeviation)));

ninth.Binomial("successes", 20, itsRate, observed: 3);

Console.WriteLine(ninth.Update(seed: 1));
```

`Update` draws the new group's deviation from its prior and weights each draw by the likelihood of the new data.
It smooths the largest weights with Pareto smoothed importance sampling, and the summary uses the smoothed weights.
If you work with the raw draws, pair them with `Weights()` in the same order. `ParetoK` says whether to trust the
weights. Above about 0.7, just a few draws carry most of the weight.

Then `Update` resamples the draws in proportion to their weights, and moves each one 10 times with steps that leave
the posterior unchanged. The draws count the same again, and the summary says that they were moved. The moves choose
fitted values only from the fit's draws, so check the effective sample size and R-hat. When the new data is strong,
write the new group in centred form, so that the fitted values can move too:
`Sigmoid(ninth.Normal("logit", ninth.Fitted("average"), ninth.Fitted("spread")))`. If there are no new parameters
to move, or you pass `moves: 0`, the summary says to fit again with all the data.

`posterior.Save` and `Posterior.Load` keep draws in a file, so the program that updates need not be the one that
fitted. [samples/Updating](samples/Updating/Program.cs) follows a child through three tests, and compares the result
with fitting again.

## Build and test

Install the .NET 11 SDK, then run:

```shell
dotnet run --project samples/QuickStart -c Release
dotnet test --solution NetMC.slnx -c Release
```

## How it works

[Design](docs/design.md) follows a model from its definition to its draws and says where to read the code for each
step. The [roadmap](docs/roadmap.md) gives the order of work. The [API proposal](docs/api-proposal.md) shows how
you would use the planned features, with examples and checks against known answers. As development moves
to [Axiotypic](https://github.com/axiotypic/axiotypic-dotnet), the [migration baseline](docs/migration-baseline.md)
records how to reproduce the existing samples, check gradients and continue saved fits.

## Licence

[GNU Affero General Public License v3.0](LICENSE).
