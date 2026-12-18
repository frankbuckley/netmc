// How do scores on a test grow with age, and how far do children of the same age differ?
//
// The scores are simulated, so the estimates can be compared with the true curve. The model is a straight line on the
// log-odds scale plus a smooth departure from it, which lets growth speed up and slow down.

using NetMC;
using static NetMC.Functions;

const int Questions = 60;
const int Children = 300;
const int FirstMonth = 24;
const int LastMonth = 96;

var random = new Random(1);
int[] ages = [.. Enumerable.Range(0, Children).Select(_ => random.Next(FirstMonth, LastMonth + 1))];
int[] scores = [.. ages.Select(age => SimulateScore(TrueShare(age), concentration: 12))];

var model = new Model();

// Describing the line by its height at two ages gives priors that are easy to judge: roughly the share of questions
// answered correctly at 24 and at 96 months. The departure moves the curve away from the line, even at those ages.
var early = model.Beta("line at 24 months", 2, 10);
var late = model.Beta("line at 96 months", 5, 2);
var slope = (Logit(late) - Logit(early)) / (LastMonth - FirstMonth);
var intercept = Logit(early) - (FirstMonth * slope);

// The length scale says how many months it takes for the departure to change much: from 8 to 40.
var lengthScale = model.Deterministic("length scale", 8 + (32 * model.Beta("length scale position", 3, 3)));
var amplitude = model.HalfNormal("amplitude", 0.5);
var departure = model.GaussianProcess(
    "departure", Hsgp.ForDomain(FirstMonth, LastMonth, shortest: 8, longest: 40), lengthScale, amplitude);

// Evaluate the curve once per month. Children of the same age share a mean but each has a separate score.
double[] months = [.. Enumerable.Range(FirstMonth, LastMonth - FirstMonth + 1)];
int[] monthOfChild = [.. ages.Select(age => age - FirstMonth)];
var mean = Curve(months)[monthOfChild];

// Children of the same age differ, so scores vary more than 60 tosses of a coin would.
var concentration = model.LogNormal("concentration", Math.Log(10), 1);
model.BetaBinomial("score", Questions, mean, concentration, observed: scores);

// The sampler evaluates this prediction only at the positions it keeps.
double[] reportAges = [24, 36, 48, 60, 72, 84, 96];
model.Deterministic("curve", Questions * Curve(reportAges));

// When the amplitude is large, a small change in the wave weights can move the curve a long way.
// A higher target acceptance probability helps NUTS take small enough steps there.
var posterior = model.Sample(draws: 1000, tune: 1000, chains: 4, targetAccept: 0.97, seed: 1);

Console.WriteLine("  age   true score   estimate   90% interval");

for (var i = 0; i < reportAges.Length; i++)
{
    var estimate = posterior["curve"].Summary(i);
    Console.WriteLine(
        $"{reportAges[i],5}   {Questions * TrueShare(reportAges[i]),10:F1}   {estimate.Mean,8:F1}"
        + $"   {estimate.Lower:F1} to {estimate.Upper:F1}");
}

var summaries = posterior.Summary();
Console.WriteLine();
Console.WriteLine(
    $"{posterior.Divergences} divergences, highest R-hat {summaries.Max(row => row.RHat):F3}, "
    + $"lowest effective sample size {summaries.Min(row => row.EffectiveSampleSize):F0}");

Expr Curve(double[] at) => Sigmoid(intercept + (slope * at) + departure.At(at));

static double TrueShare(double age) => 1 / (1 + Math.Exp(3 - (0.065 * (age - 24)) - (0.6 * Math.Sin((age - 24) / 14))));

// Each success makes the next more likely. Counts made this way follow the beta-binomial distribution.
int SimulateScore(double share, double concentration)
{
    var correct = 0;

    for (var asked = 0; asked < Questions; asked++)
    {
        if (random.NextDouble() < ((share * concentration) + correct) / (concentration + asked))
        {
            correct++;
        }
    }

    return correct;
}
