# Research plan

## Primary hypothesis

Macro-organization peaks at intermediate effective connectivity and near, but not deep inside,
the chaotic regime. The expected signature is simultaneous temporal novelty, macrostate
predictability, trajectory compressibility, sustained activity, and microscopic sensitivity
that does not immediately destroy the macrostate.

The null hypothesis is that these measurements change monotonically with interaction degree or
are explained entirely by particle density, numerical scale, or metric artifacts.

## Phase 1: establish the phase diagram

1. Validate measurements against the published Primordial Particle System reference regime at
   its reported population size and time horizon.
2. Search PPS rotation parameters and retain the whole Pareto front, not only one scalar optimum.
3. Re-evaluate retained rules over unseen initial conditions.
4. Sweep dimensions and expected neighbor counts with the same rules or matched controls.
5. Plot every metric against measured degree and finite-time Lyapunov exponent, with bootstrap
   intervals over rules and seeds.
6. Inspect trajectories only after quantitative selection to reduce cherry-picking.

The minimum useful sweep is `d ∈ {2, 3}` and `k ∈ {4, 8, 16, 32}`. Later experiments can include
1D and 4D, but visual judgment then ceases to be comparable and state-based measurements become
more important.

## Guardrails against false emergence

- Re-run with species colors permuted and rendering disabled.
- Reject rules whose ranking fails across initial conditions.
- Compare against frozen, independent random-walk, flocking, and maximally noisy controls.
- Report each metric separately; random noise is incompressible but not organized.
- Fit predictive models on held-out time ranges rather than measuring reconstruction.
- Canonicalize VLM renderings for translation, scale, palette, and camera when that observer is
  introduced.

## Phase 2: stronger search

`pps-evolve` provides a generational elitist search with CLIP-ASAL fitness. A 20-generation run of
8 single-type individuals showed the limiting factor is evaluation noise, not search: the same
genome scored between 0.51 and 0.61 across generations because each evaluation used one initial
condition. Average several replicates per genome (or hold evaluation seeds fixed across
generations) so selection responds to the rule rather than the seed.

Widening the genome helps more than widening the search. A 40-generation six-type run raised the
structured-particle fraction from 0.34 to 0.48 through 8 elite takeovers, because per-type coupling
gives mutation directions that single-type `α`/`β` cannot express. That run also exposes the next
question: structure kept rising while macro predictability fell from 0.94 to roughly 0.7, so the
scalar fitness mean is silently trading a coarse-grainable macrostate for raw aggregation. Treat
these as separate archive axes rather than one sum.

The natural behavioral archive axes are Lyapunov exponent, macro predictability, and spatial
entropy, with the state metrics kept as independent anti-shortcut objectives alongside VLM novelty.

## Phase 3: physically grounded worlds

Port the observer/search interface to Microcosmos and sweep Reynolds number as a physical control
parameter. This tests whether field-mediated interaction and low-Reynolds-number constraints
change the phase diagram. Birth, death, resource transport, and heritable local rules should be
added only after the simpler system distinguishes emergence from transient pattern formation.

## Relevant work

- [Automating the Search for Artificial Life with Foundation Models](https://arxiv.org/abs/2412.17799)
- [What Emergence Can Possibly Mean](https://arxiv.org/abs/2410.15468)
- [Large Language Models and Emergence: A Complex Systems Perspective](https://arxiv.org/abs/2506.11135)
- [Neural Particle Automata](https://arxiv.org/abs/2601.16096)
- [Microcosmos](https://arxiv.org/abs/2607.02954)
