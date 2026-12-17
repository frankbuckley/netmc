# netmc

A personal project to better understand MCMC sampling by implementing in C#.

You describe a Bayesian model in C#, and NetMC draws from its posterior with the No-U-Turn Sampler (NUTS). The style
follows [PyMC](https://www.pymc.io).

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

Console.WriteLine(model.Sample(draws: 1000, tune: 1000, chains: 4, targetAccept: 0.95, seed: 1));
```

It prints a row for each quantity, with its mean, standard deviation, 5% and 95% quantiles, effective sample size and
R-hat.

[samples/GrowthCurve](samples/GrowthCurve/Program.cs) is a larger model. It uses a Gaussian process to estimate how
test scores grow with age.

## Build and test

Install the .NET 11 SDK, then run:

```shell
dotnet run --project samples/QuickStart -c Release
dotnet test --solution NetMC.slnx -c Release
```

## How it works

[docs/design.md](docs/design.md) follows a model from its definition to its draws and says where to read the code for
each step. [docs/roadmap.md](docs/roadmap.md) lists what comes next.

## Licence

[GNU Affero General Public License v3.0](LICENSE).
