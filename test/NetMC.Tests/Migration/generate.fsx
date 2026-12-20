// Run with dotnet fsi after a Release build. Refuse to replace the original fixtures.
#I "../bin/Release/net11.0"
#r "System.Numerics.Tensors.dll"
#r "NetMC.dll"

open System
open System.IO
open NetMC

let output = Directory.CreateTempSubdirectory("NetMC-format1-")
printfn "%s" output.FullName
let save name (fit: Posterior) =
    let path = Path.Combine(output.FullName, name + ".json")
    use stream = File.Open(path, FileMode.CreateNew, FileAccess.Write)
    fit.Save stream

let seed = Nullable 1UL
let prior = Model()
let p = prior.Beta("p", Constant 2., Constant 2.)
prior.Deterministic("twice", Constant 2. * p) |> ignore
let fit = prior.Sample(draws = 32, tune = 100, chains = 2, seed = seed)

let counts = Model(fit)
let probability = counts.Deterministic("p", counts.Fitted "p")
counts.Deterministic("twice", Constant 2. * probability) |> ignore
counts.Binomial("hits", Constant 10., probability, Constant 3.)
let weighted = counts.Update(drawsEach = 1, seed = seed, moves = 0)

let precise = Model(fit)
precise.Deterministic("p", precise.Fitted "p") |> ignore
let level = precise.Normal("level", Constant 0., Constant 1.)
precise.Normal("y", level, Constant 0.001, observed = Constant 2.5)
let moved = precise.Update(drawsEach = 1, seed = seed, moves = 10)
if moved.Moves <> 10 then failwith "Expected resampling and ten moves"

save "original" fit
save "weighted" weighted
save "trimmed" (weighted.Keep "p")
save "moved" moved
save "moved-256" (precise.Update(drawsEach = 1, seed = seed, moves = 256))
