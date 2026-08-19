import zlib
from dataclasses import dataclass, fields

import numpy as np

from alife_scaling.asal_metrics import calc_open_endedness_score


def periodic_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = b - a
    return delta - np.round(delta)


def _pairwise_distances(positions: np.ndarray) -> np.ndarray:
    delta = periodic_delta(positions[:, None, :], positions[None, :, :])
    return np.linalg.norm(delta, axis=-1)


def spatial_descriptor(
    positions: np.ndarray,
    velocities: np.ndarray,
    species: np.ndarray,
    radius: float,
    species_count: int,
    histogram_bins: int = 12,
) -> np.ndarray:
    distances = _pairwise_distances(positions)
    upper = distances[np.triu_indices(len(positions), 1)]
    distance_histogram = np.histogram(upper, bins=histogram_bins, range=(0.0, 0.5))[0]
    distance_histogram = distance_histogram / max(distance_histogram.sum(), 1)

    contacts = np.zeros((species_count, species_count), dtype=np.float64)
    contact_mask = (distances < radius) & (distances > 0)
    np.add.at(contacts, (species[:, None], species[None, :]), contact_mask)
    contacts /= max(contacts.sum(), 1)

    speed = np.linalg.norm(velocities, axis=-1)
    velocity_features = np.array([speed.mean(), speed.std(), np.quantile(speed, 0.9)])
    return np.concatenate([distance_histogram, contacts.ravel(), velocity_features])


def descriptor_trajectory(
    positions: np.ndarray,
    velocities: np.ndarray,
    species: np.ndarray,
    radius: float,
    species_count: int,
) -> np.ndarray:
    return np.stack(
        [
            spatial_descriptor(p, v, species, radius, species_count)
            for p, v in zip(positions, velocities, strict=True)
        ]
    )


def historical_novelty(descriptors: np.ndarray, history_window: int = 8) -> float:
    if len(descriptors) < 2:
        return 0.0
    scale = descriptors.std(axis=0) + 1e-6
    normalized = (descriptors - descriptors.mean(axis=0)) / scale
    novelty = []
    for index in range(1, len(normalized)):
        history = normalized[max(0, index - history_window) : index]
        novelty.append(np.linalg.norm(history - normalized[index], axis=1).min())
    return float(np.mean(novelty) / np.sqrt(descriptors.shape[1]))


def asal_open_endedness(descriptors: np.ndarray) -> float:
    return asal_open_endedness_from_embeddings(descriptors)


def asal_open_endedness_from_embeddings(embeddings: np.ndarray) -> float:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)
    historical_similarity = float(calc_open_endedness_score(embeddings))
    return float(np.clip(1.0 - historical_similarity, 0.0, 1.0))


def macro_predictability(descriptors: np.ndarray) -> float:
    if len(descriptors) < 8:
        return 0.0
    split = max(4, int(0.67 * (len(descriptors) - 1)))
    x = np.column_stack([descriptors[:-1], np.ones(len(descriptors) - 1)])
    y = descriptors[1:]
    regularizer = 1e-4 * np.eye(x.shape[1])
    weights = np.linalg.solve(x[:split].T @ x[:split] + regularizer, x[:split].T @ y[:split])
    prediction = x[split:] @ weights
    baseline = np.broadcast_to(y[:split].mean(axis=0), y[split:].shape)
    model_error = np.mean((y[split:] - prediction) ** 2)
    baseline_error = np.mean((y[split:] - baseline) ** 2)
    return float(np.clip(1.0 - model_error / max(baseline_error, 1e-12), 0.0, 1.0))


def trajectory_compression(positions: np.ndarray) -> float:
    if len(positions) < 2:
        return 0.0
    displacement = periodic_delta(positions[:-1], positions[1:])
    quantized = np.round(np.clip(displacement * 512, -127, 127)).astype(np.int8).tobytes()
    compressed = zlib.compress(quantized, level=9)
    return float(np.clip(1.0 - len(compressed) / max(len(quantized), 1), 0.0, 1.0))


def spatial_entropy(positions: np.ndarray, bins_per_axis: int = 6) -> float:
    dimension = positions.shape[-1]
    cell_ids = np.floor((positions % 1.0) * bins_per_axis).astype(int)
    flat_ids = np.ravel_multi_index(cell_ids.T, (bins_per_axis,) * dimension)
    counts = np.bincount(flat_ids, minlength=bins_per_axis**dimension)
    probabilities = counts[counts > 0] / len(positions)
    entropy = -np.sum(probabilities * np.log(probabilities))
    maximum = np.log(min(len(positions), bins_per_axis**dimension))
    return float(entropy / max(maximum, 1e-12))


def finite_time_lyapunov(
    reference_positions: np.ndarray,
    perturbed_positions: np.ndarray,
    sample_dt: float,
    perturbation: float,
) -> tuple[float, np.ndarray]:
    delta = periodic_delta(reference_positions, perturbed_positions)
    separation = np.sqrt(np.mean(delta**2, axis=(1, 2)))
    valid = (separation > perturbation * 0.25) & (separation < 0.1)
    valid[0] = True
    indices = np.flatnonzero(valid)
    if len(indices) < 3 or perturbation <= 0:
        return 0.0, separation
    times = indices * sample_dt
    slope = np.polyfit(times, np.log(np.maximum(separation[indices], 1e-12)), 1)[0]
    return float(slope), separation


@dataclass(frozen=True)
class EmergenceMetrics:
    historical_novelty: float
    asal_open_endedness: float
    macro_predictability: float
    compression: float
    mean_spatial_entropy: float
    activity: float
    lyapunov: float
    final_micro_divergence: float
    final_macro_divergence: float
    micro_macro_separation: float

    def as_dict(self) -> dict[str, float]:
        return {field.name: float(getattr(self, field.name)) for field in fields(self)}


def evaluate_trajectory(
    positions: np.ndarray,
    velocities: np.ndarray,
    species: np.ndarray,
    perturbed_positions: np.ndarray,
    perturbed_velocities: np.ndarray,
    radius: float,
    species_count: int,
    sample_dt: float,
    perturbation: float,
) -> EmergenceMetrics:
    descriptors = descriptor_trajectory(positions, velocities, species, radius, species_count)
    perturbed_descriptors = descriptor_trajectory(
        perturbed_positions, perturbed_velocities, species, radius, species_count
    )
    lyapunov, separation = finite_time_lyapunov(
        positions, perturbed_positions, sample_dt, perturbation
    )
    macro_difference = np.linalg.norm(descriptors - perturbed_descriptors, axis=1)
    final_micro = float(separation[-1])
    final_macro = float(macro_difference[-1] / np.sqrt(descriptors.shape[1]))
    speed = np.linalg.norm(velocities, axis=-1)
    return EmergenceMetrics(
        historical_novelty=historical_novelty(descriptors),
        asal_open_endedness=asal_open_endedness(descriptors),
        macro_predictability=macro_predictability(descriptors),
        compression=trajectory_compression(positions),
        mean_spatial_entropy=float(np.mean([spatial_entropy(p) for p in positions])),
        activity=float(np.mean(speed)),
        lyapunov=lyapunov,
        final_micro_divergence=final_micro,
        final_macro_divergence=final_macro,
        micro_macro_separation=float(final_micro / max(final_macro, 1e-6)),
    )


def pareto_front(values: np.ndarray) -> np.ndarray:
    """Return a mask for rows not dominated when every column is maximized."""
    values = np.asarray(values)
    efficient = np.ones(len(values), dtype=bool)
    for index, candidate in enumerate(values):
        dominated = np.all(values >= candidate, axis=1) & np.any(values > candidate, axis=1)
        dominated[index] = False
        if np.any(dominated):
            efficient[index] = False
    return efficient


def pps_density_metrics(positions: np.ndarray, radius: float) -> dict[str, float]:
    counts = []
    for frame in positions:
        distances = _pairwise_distances(frame)
        counts.append(np.sum((distances < radius) & (distances > 0), axis=1))
    counts_array = np.asarray(counts)
    structured = counts_array >= 13
    density_states = np.stack(
        [
            counts_array < 13,
            (counts_array >= 13) & (counts_array <= 15),
            (counts_array >= 16) & (counts_array <= 35),
            counts_array > 35,
        ],
        axis=-1,
    ).mean(axis=1)
    state_distribution = density_states.mean(axis=0)
    positive_probabilities = state_distribution[state_distribution > 0]
    state_entropy = -np.sum(positive_probabilities * np.log(positive_probabilities))
    return {
        "structured_fraction": float(structured.mean()),
        "final_structured_fraction": float(structured[-1].mean()),
        "neighbor_count_variance": float(counts_array.var()),
        "density_state_entropy": float(state_entropy),
    }
