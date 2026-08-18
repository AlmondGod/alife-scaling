import argparse
from pathlib import Path

from alife_scaling.config import SimulationConfig
from alife_scaling.experiments import run_search, run_sweep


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
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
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
