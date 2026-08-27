# ALife Scaling

An experimental harness for asking when local particle interactions produce persistent,
predictively compressible macro-organization instead of equilibrium or noise.

The first experiment varies spatial dimension and effective connectivity while holding the
expected neighbor count constant. This avoids the common confound where a 3D system has a
different interaction graph simply because the volume of an interaction ball changed.

## Quick start

```bash
uv sync --extra dev

# Search asymmetric species-interaction matrices.
uv run alife-scaling search \
  --dimension 2 --neighbors 16 \
  --particles 192 --candidates 32 --replicates 3 \
  --output outputs/search

# Search the two-parameter Primordial Particle System rule.
uv run alife-scaling pps-search \
  --particles 800 --world-size 100 --steps 1000 \
  --candidates 32 --replicates 3 \
  --output outputs/pps-search

# Use CLIP image embeddings in the ASAL objective.
uv sync --extra clip
uv run alife-scaling pps-search \
  --observer clip --clip-frames 16 \
  --particles 800 --world-size 100 --steps 1000 \
  --candidates 32 --replicates 3 \
  --output outputs/pps-clip-search

# Test the dimension × effective-connectivity hypothesis.
uv run alife-scaling sweep \
  --dimensions 2 3 --neighbors 4 8 16 32 \
  --particles 192 --replicates 3 \
  --output outputs/sweep
```

Search writes per-run and aggregate metrics, every interaction matrix, the Pareto membership,
and a GIF of the highest screening-ranked candidate. Sweep writes raw observations, grouped
mean/standard-deviation summaries, and complete metadata as CSV/JSON. Outputs are designed to be
analyzed without rerunning the simulation.

## What is controlled

For `N` particles in `d` dimensions on a unit torus, the interaction radius is

```text
r = (k / ((N - 1) V_d))^(1/d)
```

where `k` is the requested expected neighbor count and `V_d` is the volume of the unit ball.
Forces are averaged over each particle's observed neighbors. Dimension therefore changes the
geometry and topology available to the particles without trivially changing interaction degree
or force scale.

The simulator uses periodic boundaries, dynamic neighborhoods, asymmetric species interactions,
and damped second-order motion. Its blocked JAX force calculation bounds intermediate memory at
`O(block_size × N × d)`. Compute remains `O(N²)`, making this a controlled baseline rather than a
claim of production-scale particle performance.

## Measurements

Each candidate is evaluated from paired rollouts separated by a tiny initial perturbation:

- **Historical novelty** measures movement through a translation-invariant descriptor space.
- **ASAL open-endedness** applies Sakana's historical-nearest-neighbor similarity metric to
  normalized state-derived embeddings.
- **Macro predictability** tests whether a small model predicts held-out descriptor dynamics.
- **Compression** is a lossless-compression proxy for trajectory description length.
- **Spatial entropy and activity** reject frozen or collapsed worlds.
- **Finite-time Lyapunov exponent** estimates microscopic sensitivity.
- **Micro/macro separation** tests whether microstates diverge while coarse behavior remains close.

No single number is labeled “emergence.” Search preserves the metric vector and identifies the
Pareto front. `screening_score` is only a mean percentile rank used to select one artifact for
visual inspection; it is not a scientific endpoint.

This first version deliberately uses state-derived descriptors rather than a VLM. A VLM can be
added as a second observer, but it should not be the only one because rendering choices, camera
motion, and familiar-looking shapes can dominate its score.

The ASAL metric implementation is adapted from SakanaAI's Apache-licensed
[`asal_metrics.py`](https://github.com/SakanaAI/asal/blob/main/asal_metrics.py). The observer is
pluggable: current searches use simulation-state embeddings, while a CLIP/VLM observer can be
added without changing the search objective.

With `--observer clip`, the simulator density-renders evenly sampled frames at CLIP resolution,
embeds them with `openai/clip-vit-base-patch32`, and uses those normalized embeddings for ASAL
historical novelty. `--clip-prompt "..."` additionally includes ASAL text-target alignment as an
objective. CLIP dependencies and model weights are optional so state-only experiments remain
lightweight and offline-capable.

Near-constant objective columns are treated as neutral during ranking, preventing floating-point
noise in a collapsed observer from deciding the selected candidate.

## Iterative evolution

`pps-evolve` runs a generational elitist search instead of one random batch:

```bash
uv run alife-scaling pps-evolve \
  --observer clip --generations 20 --population 8 --elites 2 \
  --particles 800 --world-size 100 --steps 1000 \
  --seed 11 --output outputs/pps-evolve-clip
```

Each generation evaluates the whole population, keeps the top `--elites` genomes unchanged, and
fills the rest with Gaussian mutations of sampled parents (`α` wraps at 360°, `β` clips to
`[0°, 60°]`). Fitness is the mean of bounded metrics rather than a within-generation percentile, so
scores are comparable across generations.

Every generation contributes its best individual's final frame to `contact_sheet.png`, labeled with
generation, `α`, `β`, and open-endedness, alongside `generations.csv`, per-individual `runs.csv`,
and a GIF of the best genome overall. Elites are re-evaluated on a fresh seed each generation, so a
genome's recorded fitness includes initial-condition variance rather than hiding it.

## Plots

```bash
uv sync --extra plot
uv run alife-scaling plot \
  --run "1 type=outputs/pps-evolve-clip/generations.csv" \
  --run "6 types=outputs/pps-evolve-6type/generations.csv" \
  --output outputs/evolution-comparison.png
```

The figure shows best fitness per generation, structure against predictability over time, and the
tradeoff scatter colored by generation. Repeat `--run LABEL=PATH` to overlay runs.

## Relating the measures

```bash
uv run alife-scaling analyze \
  --runs outputs/*/runs.csv \
  --cost-dir outputs/pps-evolve-6type \
  --output outputs/analysis
```

Writes a Spearman correlation matrix with Fisher confidence intervals over every metric shared by
the supplied runs, a figure, and an analytic compute-cost table. `cost.py` documents why the FLOP
counts are analytic rather than taken from XLA. See `RESEARCH.md` for the measured result, which
contradicts the assumption that the least compressible world is the most emergent.

## Multiple particle types

`--types K` generalizes the homogeneous model to `K` interacting types:

```text
Δφ = α_a + β_a · (Σ_j |w_ab|) · sign(Σ_right w_ab − Σ_left w_ab)
```

Each particle of type `a` keeps its own fixed rotation `α_a` and density response `β_a`, and the
coupling `w_ab ∈ [-1, 1]` weights how strongly type `b` neighbors count. Crowding uses `|w|` while
the turn direction uses signed sums, so a negative coupling genuinely reverses which way a particle
turns instead of cancelling itself out. With `K = 1` and `w = 1` the rule is identical to the
published law, which `tests/test_pps.py` asserts trajectory-for-trajectory against a six-type world
with uniform coupling.

Evolution genomes are `2K + K²` values (per-type `α`, per-type `β`, flattened coupling) mutated with
separate sigmas per block, and multi-type runs render particles by type instead of by density.

## Primordial Particle System

`pps-search` implements the motion law from Schmickl, Stefanec, and Crailsheim (2016):

```text
Δφ = α + β N sign(R - L)
```

Every homogeneous particle moves at constant speed and turns according to the number of neighbors
to its left and right. Candidate zero is always the published parameter reference (`α=180°`,
`β=17°`, `r=5`, `v=0.67`, density `0.08`). The remaining candidates search `α ∈ [0°, 360°]`
and `β ∈ [0°, 60°]`. Outputs include separate GIFs for the canonical and best-ranked systems. The
paper's population experiments used 5,000 particles and up to 100,000 steps, so smaller default
runs are search smoke tests rather than positive-control replications.

The simulator preserves the model's shuffled asynchronous updates: each particle senses, turns,
and moves before the next particle acts. The complete nested update loop is compiled by JAX.
Density colors follow the published outer-neighbor thresholds, and PPS-specific metrics measure
the fraction and diversity of dense structures.

Reference: [How a life-like system emerges from a simplistic particle motion
law](https://doi.org/10.1038/srep37969).

## Development

```bash
uv run pytest
uv run ruff check .
```

See [RESEARCH.md](RESEARCH.md) for the hypothesis, analysis plan, and extension path to ASAL and
Microcosmos.
