import argparse
import csv
from pathlib import Path

from alife_scaling.analysis import (
    correlate,
    cost_table,
    load_runs,
    shared_metrics,
    write_correlations,
)
from alife_scaling.config import SimulationConfig
from alife_scaling.experiments import (
    run_pps_evolution,
    run_pps_search,
    run_search,
    run_sweep,
)
from alife_scaling.plots import plot_correlations, plot_evolution
from alife_scaling.pps import PPSConfig


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--particles", type=int, default=192)
    parser.add_argument("--species", type=int, default=4)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--sample-every", type=int, default=8)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perturbation", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alife-scaling",
        description="Run controlled particle-world emergence experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    sweep = commands.add_parser("sweep", help="sweep dimension and effective connectivity")
    _add_common_arguments(sweep)
    sweep.add_argument("--dimensions", type=int, nargs="+", default=[2, 3])
    sweep.add_argument("--neighbors", type=float, nargs="+", default=[4, 8, 16, 32])

    search = commands.add_parser("search", help="search interaction rules")
    _add_common_arguments(search)
    search.add_argument("--dimension", type=int, default=2)
    search.add_argument("--neighbors", type=float, default=16)
    search.add_argument("--candidates", type=int, default=32)

    pps_search = commands.add_parser("pps-search", help="search Primordial Particle Systems")
    pps_search.add_argument("--particles", type=int, default=800)
    pps_search.add_argument("--world-size", type=float, default=100.0)
    pps_search.add_argument("--radius", type=float, default=5.0)
    pps_search.add_argument("--speed", type=float, default=0.67)
    pps_search.add_argument("--alpha", type=float, default=180.0)
    pps_search.add_argument("--beta", type=float, default=17.0)
    pps_search.add_argument("--types", type=int, default=1)
    pps_search.add_argument("--steps", type=int, default=1_000)
    pps_search.add_argument("--sample-every", type=int, default=10)
    pps_search.add_argument("--candidates", type=int, default=32)
    pps_search.add_argument("--replicates", type=int, default=3)
    pps_search.add_argument("--seed", type=int, default=0)
    pps_search.add_argument("--perturbation", type=float, default=1e-4)
    pps_search.add_argument("--observer", choices=["state", "clip"], default="state")
    pps_search.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    pps_search.add_argument("--clip-frames", type=int, default=16)
    pps_search.add_argument("--clip-batch-size", type=int, default=16)
    pps_search.add_argument("--clip-prompt")
    pps_search.add_argument("--output", type=Path, required=True)

    evolve = commands.add_parser("pps-evolve", help="evolve Primordial Particle Systems")
    evolve.add_argument("--particles", type=int, default=800)
    evolve.add_argument("--world-size", type=float, default=100.0)
    evolve.add_argument("--radius", type=float, default=5.0)
    evolve.add_argument("--speed", type=float, default=0.67)
    evolve.add_argument("--alpha", type=float, default=180.0)
    evolve.add_argument("--beta", type=float, default=17.0)
    evolve.add_argument("--types", type=int, default=1)
    evolve.add_argument("--steps", type=int, default=1_000)
    evolve.add_argument("--sample-every", type=int, default=10)
    evolve.add_argument("--generations", type=int, default=20)
    evolve.add_argument("--population", type=int, default=8)
    evolve.add_argument("--elites", type=int, default=2)
    evolve.add_argument("--alpha-sigma", type=float, default=30.0)
    evolve.add_argument("--beta-sigma", type=float, default=6.0)
    evolve.add_argument("--coupling-sigma", type=float, default=0.2)
    evolve.add_argument("--seed", type=int, default=0)
    evolve.add_argument("--perturbation", type=float, default=1e-4)
    evolve.add_argument("--observer", choices=["state", "clip"], default="clip")
    evolve.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    evolve.add_argument("--clip-frames", type=int, default=16)
    evolve.add_argument("--clip-batch-size", type=int, default=16)
    evolve.add_argument("--clip-prompt")
    evolve.add_argument("--columns", type=int, default=5)
    evolve.add_argument("--output", type=Path, required=True)

    plot = commands.add_parser("plot", help="plot evolution runs")
    plot.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="label and generations.csv path; repeat to overlay runs",
    )
    plot.add_argument("--output", type=Path, required=True)

    analyze = commands.add_parser("analyze", help="relate emergence measures and compute cost")
    analyze.add_argument("--runs", type=Path, nargs="+", required=True, help="runs.csv paths")
    analyze.add_argument("--cost-dir", type=Path, nargs="*", default=[], help="experiment dirs")
    analyze.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        rows = load_runs(args.runs)
        metrics = shared_metrics(rows)
        result = correlate(rows, metrics)
        args.output.mkdir(parents=True, exist_ok=True)
        write_correlations(result, args.output / "correlations.csv")
        plot_correlations(result, rows, args.output / "correlations.png")
        if args.cost_dir:
            costs = cost_table(list(args.cost_dir))
            if costs:
                with (args.output / "costs.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(costs[0]))
                    writer.writeheader()
                    writer.writerows(costs)
        print(f"Analyzed {len(rows)} runs over {len(metrics)} metrics into {args.output}")
        return

    if args.command == "plot":
        runs = {}
        for entry in args.run:
            label, _, path = entry.partition("=")
            if not path:
                raise SystemExit(f"--run expects LABEL=PATH, got {entry!r}")
            runs[label] = Path(path)
        plot_evolution(runs, args.output)
        print(f"Wrote {args.output}")
        return

    if args.command == "pps-evolve":
        config = PPSConfig(
            particles=args.particles,
            world_size=args.world_size,
            interaction_radius=args.radius,
            speed=args.speed,
            alpha_degrees=args.alpha,
            beta_degrees=args.beta,
            types=args.types,
            steps=args.steps,
            sample_every=args.sample_every,
        ).validate()
        history = run_pps_evolution(
            args.output,
            config,
            args.generations,
            args.population,
            args.elites,
            args.seed,
            args.perturbation,
            args.alpha_sigma,
            args.beta_sigma,
            args.coupling_sigma,
            args.observer,
            args.clip_model,
            args.clip_frames,
            args.clip_batch_size,
            args.clip_prompt,
            args.columns,
        )
        best = max(history, key=lambda generation: generation["fitness"])
        print(
            f"Best generation: {best['generation']} "
            f"(mean alpha={best['mean_alpha_degrees']:.2f}, "
            f"mean beta={best['mean_beta_degrees']:.2f}, "
            f"fitness={best['fitness']:.3f}); wrote results to {args.output}"
        )
        return

    if args.command == "pps-search":
        config = PPSConfig(
            particles=args.particles,
            world_size=args.world_size,
            interaction_radius=args.radius,
            speed=args.speed,
            alpha_degrees=args.alpha,
            beta_degrees=args.beta,
            types=args.types,
            steps=args.steps,
            sample_every=args.sample_every,
        ).validate()
        candidates = run_pps_search(
            args.output,
            config,
            args.candidates,
            args.replicates,
            args.seed,
            args.perturbation,
            args.observer,
            args.clip_model,
            args.clip_frames,
            args.clip_batch_size,
            args.clip_prompt,
        )
        best = max(candidates, key=lambda candidate: candidate["screening_score"])
        print(
            f"Best PPS candidate: {best['candidate']} "
            f"(alpha={best['alpha_degrees']:.2f}, beta={best['beta_degrees']:.2f}, "
            f"score={best['screening_score']:.3f}); wrote results to {args.output}"
        )
        return

    base_config = SimulationConfig(
        particles=args.particles,
        species=args.species,
        steps=args.steps,
        sample_every=args.sample_every,
    ).validate()
    if args.command == "sweep":
        rows = run_sweep(
            args.output,
            base_config,
            args.dimensions,
            args.neighbors,
            args.replicates,
            args.seed,
            args.perturbation,
        )
        print(f"Wrote {len(rows)} runs to {args.output / 'sweep.csv'}")
        return

    config = base_config.with_changes(
        dimension=args.dimension,
        expected_neighbors=args.neighbors,
    )
    candidates = run_search(
        args.output,
        config,
        args.candidates,
        args.replicates,
        args.seed,
        args.perturbation,
    )
    best = max(candidates, key=lambda candidate: candidate["screening_score"])
    print(
        f"Best screening candidate: {best['candidate']} "
        f"(score={best['screening_score']:.3f}); wrote results to {args.output}"
    )


if __name__ == "__main__":
    main()
