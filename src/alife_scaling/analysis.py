import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CANDIDATE_METRICS = [
    "compression",
    "clip_asal_open_endedness",
    "asal_open_endedness",
    "historical_novelty",
    "macro_predictability",
    "structured_fraction",
    "density_state_entropy",
    "mean_spatial_entropy",
    "activity",
    "lyapunov",
    "micro_macro_separation",
]


def load_runs(paths: list[Path]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for path in paths:
        for row in csv.DictReader(path.open()):
            parsed = {"source": path.parent.name}
            for name, value in row.items():
                if name == "genome":
                    continue
                try:
                    parsed[name] = float(value)
                except (TypeError, ValueError):
                    continue
            rows.append(parsed)
    if not rows:
        raise ValueError("no runs found to analyze")
    return rows


def shared_metrics(rows: list[dict[str, float]], metrics: list[str] | None = None) -> list[str]:
    metrics = metrics or CANDIDATE_METRICS
    return [
        name for name in metrics if sum(name in row for row in rows) >= max(8, int(0.5 * len(rows)))
    ]


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    for index in np.flatnonzero(counts > 1):
        tied = inverse == index
        ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 3 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return float("nan")
    return float(np.corrcoef(_ranks(first), _ranks(second))[0, 1])


def fisher_interval(correlation: float, count: int) -> tuple[float, float]:
    if count < 4 or not np.isfinite(correlation) or abs(correlation) >= 1:
        return (float("nan"), float("nan"))
    z = np.arctanh(correlation)
    spread = 1.96 / np.sqrt(count - 3)
    return (float(np.tanh(z - spread)), float(np.tanh(z + spread)))


@dataclass(frozen=True)
class CorrelationResult:
    metrics: list[str]
    matrix: np.ndarray
    counts: np.ndarray

    def pairs(self) -> list[dict[str, object]]:
        results = []
        for first in range(len(self.metrics)):
            for second in range(first + 1, len(self.metrics)):
                correlation = float(self.matrix[first, second])
                count = int(self.counts[first, second])
                low, high = fisher_interval(correlation, count)
                results.append(
                    {
                        "metric_a": self.metrics[first],
                        "metric_b": self.metrics[second],
                        "spearman": correlation,
                        "runs": count,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
        return sorted(results, key=lambda pair: -abs(pair["spearman"]))


def correlate(rows: list[dict[str, float]], metrics: list[str]) -> CorrelationResult:
    size = len(metrics)
    matrix = np.full((size, size), np.nan)
    counts = np.zeros((size, size), dtype=int)
    for first in range(size):
        for second in range(size):
            paired = [
                (row[metrics[first]], row[metrics[second]])
                for row in rows
                if metrics[first] in row and metrics[second] in row
            ]
            counts[first, second] = len(paired)
            if len(paired) < 3:
                continue
            values = np.array(paired)
            matrix[first, second] = spearman(values[:, 0], values[:, 1])
    return CorrelationResult(metrics, matrix, counts)


def write_correlations(result: CorrelationResult, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    pairs = result.pairs()
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    return output


def cost_table(output_dirs: list[Path]) -> list[dict[str, object]]:
    from alife_scaling.cost import analytic_pps_flops, measure_pps_rollout
    from alife_scaling.pps import PPSConfig

    rows: list[dict[str, object]] = []
    for directory in output_dirs:
        metadata_path = next(
            (
                candidate
                for candidate in (directory / "evolution.json", directory / "search.json")
                if candidate.exists()
            ),
            None,
        )
        if metadata_path is None:
            continue
        metadata = json.loads(metadata_path.read_text())
        config_fields = metadata.get("config", {})
        if "world_size" not in config_fields:
            continue
        config = PPSConfig(**config_fields).validate()
        evaluations = _count_evaluations(directory)
        cost = measure_pps_rollout(config.with_changes(steps=min(config.steps, 100)))
        scale = config.steps / min(config.steps, 100)
        rows.append(
            {
                "source": directory.name,
                "particles": config.particles,
                "types": config.types,
                "steps": config.steps,
                "evaluations": evaluations,
                "analytic_flops_per_rollout": analytic_pps_flops(config),
                "analytic_flops_total": analytic_pps_flops(config) * 2 * evaluations,
                "peak_temp_bytes": cost.peak_temp_bytes * scale,
                "trajectory_bytes": cost.trajectory_bytes * scale,
                "seconds_per_rollout": cost.seconds * scale,
            }
        )
    return rows


def _count_evaluations(directory: Path) -> int:
    runs = directory / "runs.csv"
    if not runs.exists():
        return 0
    with runs.open() as handle:
        return max(sum(1 for _ in handle) - 1, 0)
