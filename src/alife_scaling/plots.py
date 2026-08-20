import csv
from pathlib import Path


def read_generations(path: Path) -> dict[str, list[float]]:
    rows = list(csv.DictReader(path.open()))
    if not rows:
        raise ValueError(f"{path} has no generations to plot")
    numeric_columns = [
        name for name, value in rows[0].items() if name != "genome" and _is_number(value)
    ]
    return {name: [float(row[name]) for row in rows] for name in numeric_columns}


def _is_number(value: str) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def plot_evolution(runs: dict[str, Path], output: Path) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("plotting requires the optional extra: uv sync --extra plot") from error

    series = {label: read_generations(path) for label, path in runs.items()}
    scatters = []
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for index, (label, data) in enumerate(series.items()):
        color = colors[index % len(colors)]
        generations = data["generation"]
        axes[0].plot(generations, data["fitness"], color=color, label=label, linewidth=1.8)
        axes[1].plot(
            generations, data["structured_fraction"], color=color, label=f"{label} structure"
        )
        axes[1].plot(
            generations,
            data["macro_predictability"],
            color=color,
            linestyle="--",
            label=f"{label} predictability",
        )
        points = axes[2].scatter(
            data["macro_predictability"],
            data["structured_fraction"],
            c=generations,
            cmap="viridis",
            s=30,
            marker="o" if index == 0 else "^",
            edgecolor="none",
            label=label,
        )
        scatters.append(points)

    axes[0].set_title("Best fitness per generation")
    axes[0].set_xlabel("generation")
    axes[0].set_ylabel("absolute fitness")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Structure rises while predictability falls")
    axes[1].set_xlabel("generation")
    axes[1].set_ylabel("metric value")
    axes[1].legend(fontsize=7)

    axes[2].set_title("Tradeoff, colored by generation")
    axes[2].set_xlabel("macro predictability")
    axes[2].set_ylabel("structured fraction")
    axes[2].legend(fontsize=8, loc="upper right")
    figure.colorbar(scatters[-1], ax=axes[2], label="generation")

    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output
