// A child joins a study after its model has been fitted. What can be said about them after each test, without fitting
// the model again?
//
// The scores are simulated. The model gives each child a starting level and assumes that the log odds of a correct
// answer grow at the same rate for all children. An update reuses the draws of the fit. See section 6 of docs/design.md.

using System.Diagnostics;
using NetMC;
using static NetMC.Functions;

const int Questions = 40;
const int Children = 60;
const string Start = "log odds at 24 months";
const string Growth = "growth each month";
const string Spread = "spread between children";
const string At60 = "score at 60 months";

// Each child is tested three times, a year apart.
var random = new Random(1);
var child = new List<int>();
var months = new List<double>();
var scores = new List<int>();

for (var i = 0; i < Children; i++)
{
    var standing = SimulateNormal();
    var first = random.Next(24, 49);

    for (var test = 0; test < 3; test++)
    {
        child.Add(i);
        months.Add(first + (12 * test));
        scores.Add(SimulateScore(months[^1], standing));
    }
}

var watch = Stopwatch.StartNew();
var fit = Study(Children).Sample(draws: 1000, tune: 1000, chains: 4, targetAccept: 0.9, seed: 1);
Console.WriteLine($"Fitted {Children} children in {watch.Elapsed.TotalSeconds:F1} s, with {fit.Divergences} divergences.");

// Another program could load the population parameters later. It needs none of the individual standings.
var path = Path.Combine(Path.GetTempPath(), $"netmc-updating-{Guid.NewGuid():N}.json");
Posterior population;
try
{
    fit.Keep(Start, Growth, Spread).Save(path);
    population = Posterior.Load(path);
    Console.WriteLine($"Saved {new FileInfo(path).Length / 1024} KB of population draws.");
}
finally
{
    File.Delete(path);
}

// The new child is well above average, and is tested at 30, 42 and 54 months.
const double TrueStanding = 1.2;
double[] testedAt = [30, 42, 54];
int[] newScores = [.. testedAt.Select(age => SimulateScore(age, TrueStanding))];

Console.WriteLine();
Console.WriteLine($"The new child's expected score at 60 months is really {Questions * TrueShare(60, TrueStanding):F1}.");
Console.WriteLine("tests   estimate   90% interval   effective sample size   Pareto k   time");

for (var tests = 0; tests <= testedAt.Length; tests++)
{
    watch.Restart();
    var updated = Update(population, testedAt[..tests], newScores[..tests]);
    Report($"{tests,5}", updated[At60].Summary(), updated.ParetoK, watch.Elapsed);
}

// Compare the update with a fresh fit using all three scores. Expect some Monte Carlo variation.
for (var test = 0; test < testedAt.Length; test++)
{
    child.Add(Children);
    months.Add(testedAt[test]);
    scores.Add(newScores[test]);
}

watch.Restart();
var refit = Study(Children + 1).Sample(draws: 1000, tune: 1000, chains: 4, targetAccept: 0.9, seed: 2);
Report("refit", refit[At60].Summary(Children), double.NaN, watch.Elapsed);

// The model of the study. It also works out each child's expected score at 60 months.
Model Study(int children)
{
    var model = new Model();
    var start = model.Normal(Start, -1, 1.5);
    var growth = model.HalfNormal(Growth, 0.1);
    var spread = model.HalfNormal(Spread, 1);

    // How far each child is from the average, in units of the spread between children.
    var standing = model.Normal("standing", 0, 1, new Dimension("child", children));

    model.Binomial(
        "score", Questions, Share(start, growth, spread * standing[[.. child]], [.. months]), observed: scores.ToArray());
    model.Deterministic(At60, Questions * Share(start, growth, spread * standing, [60]));
    return model;
}

// The model of one more child. It has the same formula, but takes what the study estimated from the fit's draws.
Posterior Update(Posterior from, double[] ages, int[] observed)
{
    var model = new Model(from);
    var start = model.Fitted(Start);
    var growth = model.Fitted(Growth);
    var spread = model.Fitted(Spread);

    // Nothing is known about the new child yet, so their standing is drawn from its prior: ten values for each draw
    // of the fit. The data then gives more weight to the values that agree with it.
    var standing = model.Normal("standing", 0, 1);

    if (ages.Length > 0)
    {
        model.Binomial("score", Questions, Share(start, growth, spread * standing, ages), observed: observed);
    }

    model.Deterministic(At60, Questions * Share(start, growth, spread * standing, [60]));
    return model.Update(drawsEach: 10, seed: 1);
}

static Expr Share(Expr start, Expr growth, Expr level, double[] ages) =>
    Sigmoid(start + (growth * ages.Select(static age => age - 24).ToArray()) + level);

// Pareto k says whether the weights of an update can be trusted. Draws without weights have none.
static void Report(string label, ElementSummary estimate, double paretoK, TimeSpan time) =>
    Console.WriteLine(
        $"{label}   {estimate.Mean,8:F1}   {estimate.Lower:F1} to {estimate.Upper:F1}"
        + $"   {estimate.EffectiveSampleSize,21:F0}   {(double.IsNaN(paretoK) ? string.Empty : paretoK.ToString("F2")),8}"
        + $"   {time.TotalMilliseconds:F0} ms");

static double TrueShare(double age, double standing) =>
    1 / (1 + Math.Exp(2 - (0.06 * (age - 24)) - (0.8 * standing)));

int SimulateScore(double age, double standing) =>
    Enumerable.Range(0, Questions).Count(_ => random.NextDouble() < TrueShare(age, standing));

// The Box–Muller method.
double SimulateNormal() =>
    Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
