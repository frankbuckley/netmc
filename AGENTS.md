# Agent instructions

This repository is public. Never commit a secret, personal data or anything from a private repository. Use synthetic
data in tests and samples.

- **Purpose:** the code should help a reader understand MCMC. Prefer clear code to clever code, and cite the paper an
  algorithm comes from. Read [docs/design.md](docs/design.md) before changing the library.
- **Build and test:** `dotnet test --solution NetMC.slnx -c Release`.
- **Correctness:** a faulty sampler still produces plausible numbers. Test against known answers, as
  [docs/design.md](docs/design.md#how-it-is-tested) describes. Fix the cause of a failure rather than widen a tolerance
  or change a seed.
- **Performance:** measure before and after, in a Release build.
- **Packages:** put versions in `Directory.Packages.props`.
- **Warnings are errors.** If you must suppress one, keep it narrow and say why.
- **Commits:** use Conventional Commits, `type(scope): description`.
