from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLORS = [
    (239, 71, 111),
    (17, 138, 178),
    (6, 214, 160),
    (255, 209, 102),
    (131, 56, 236),
    (255, 127, 80),
]


def render_gif(
    positions: np.ndarray,
    species: np.ndarray,
    output: Path,
    image_size: int = 512,
    particle_radius: int = 3,
    frame_duration_ms: int = 80,
) -> None:
    frames = []
    for frame_positions in positions:
        image = Image.new("RGB", (image_size, image_size), (8, 12, 20))
        draw = ImageDraw.Draw(image)
        for position, particle_species in zip(frame_positions, species, strict=True):
            x, y = position[:2] * image_size
            draw.ellipse(
                (
                    x - particle_radius,
                    y - particle_radius,
                    x + particle_radius,
                    y + particle_radius,
                ),
                fill=COLORS[int(particle_species) % len(COLORS)],
            )
        frames.append(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=True,
    )
