// How much do success rates differ between groups, and what is each group's rate?
//
// A small group's own rate is a noisy estimate. This model also learns how far groups vary, and uses that to pull
// each estimate towards the average: a long way for small groups, hardly at all for large ones.

using NetMC;
using static NetMC.Functions;

int[] trials = [12, 45, 8, 110, 30, 22, 64, 5];
int[] successes = [3, 21, 1, 62, 9, 14, 25, 4];

var model = new Model();
var group = new Dimension("group", trials.Length);

var average = model.Normal("average", 0, 1.5);
var spread = model.HalfNormal("spread", 1);

// Sampling a standard deviation for each group, rather than its effect, avoids a shape that NUTS explores badly.
var deviation = model.Normal("deviation", 0, 1, group);
var rate = model.Deterministic("rate", Sigmoid(average + (spread * deviation)));

model.Binomial("successes", trials, rate, observed: successes);

// The default target of 0.8 often gives a few divergences here, where the spread is small and the posterior narrows.
// Shorter steps get through it.
Console.WriteLine(model.Sample(draws: 1000, tune: 1000, chains: 4, targetAccept: 0.95, seed: 1));
