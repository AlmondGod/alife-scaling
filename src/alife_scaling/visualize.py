from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


def render_density_gif(
    positions: np.ndarray,
    radius: float,
    output: Path,
    image_size: int = 512,
    particle_radius: int = 2,
    frame_duration_ms: int = 80,
) -> None:
    frames = render_density_frames(positions, radius, image_size, particle_radius)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=True,
    )


def render_density_frames(
    positions: np.ndarray,
    radius: float,
    image_size: int = 512,
    particle_radius: int = 2,
) -> list[Image.Image]:
    frames = []
    density_colors = np.array(
        [(60, 100, 80), (181, 101, 29), (17, 138, 178), (255, 209, 102)], dtype=np.uint8
    )
    for frame_positions in positions:
        delta = frame_positions[:, None, :] - frame_positions[None, :, :]
        delta -= np.round(delta)
        distances = np.linalg.norm(delta, axis=-1)
        counts = np.sum((distances < radius) & (distances > 0), axis=1)
        classes = np.select(
            [counts < 13, counts <= 15, counts <= 35],
            [0, 1, 2],
            default=3,
        )
        image = Image.new("RGB", (image_size, image_size), (8, 12, 20))
        draw = ImageDraw.Draw(image)
        for position, density_class in zip(frame_positions, classes, strict=True):
            x, y = position * image_size
            color = tuple(density_colors[density_class])
            draw.ellipse(
                (
                    x - particle_radius,
                    y - particle_radius,
                    x + particle_radius,
                    y + particle_radius,
                ),
                fill=color,
            )
        frames.append(image)
    return frames


def render_type_frames(
    positions: np.ndarray,
    types: np.ndarray,
    image_size: int = 512,
    particle_radius: int = 2,
) -> list[Image.Image]:
    frames = []
    for frame_positions in positions:
        image = Image.new("RGB", (image_size, image_size), (8, 12, 20))
        draw = ImageDraw.Draw(image)
        for position, particle_type in zip(frame_positions, types, strict=True):
            x, y = position * image_size
            draw.ellipse(
                (
                    x - particle_radius,
                    y - particle_radius,
                    x + particle_radius,
                    y + particle_radius,
                ),
                fill=COLORS[int(particle_type) % len(COLORS)],
            )
        frames.append(image)
    return frames


def render_type_gif(
    positions: np.ndarray,
    types: np.ndarray,
    output: Path,
    image_size: int = 512,
    particle_radius: int = 2,
    frame_duration_ms: int = 80,
) -> None:
    frames = render_type_frames(positions, types, image_size, particle_radius)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=True,
    )


def render_contact_sheet(
    tiles: list[Image.Image],
    labels: list[str],
    output: Path,
    columns: int = 5,
    tile_size: int = 256,
    label_height: int = 26,
    padding: int = 6,
) -> None:
    if not tiles:
        raise ValueError("contact sheet needs at least one tile")
    if len(tiles) != len(labels):
        raise ValueError("tiles and labels must have the same length")
    columns = max(1, min(columns, len(tiles)))
    rows = (len(tiles) + columns - 1) // columns
    cell_width = tile_size + padding
    cell_height = tile_size + label_height + padding
    sheet = Image.new(
        "RGB",
        (columns * cell_width + padding, rows * cell_height + padding),
        (18, 22, 30),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (tile, label) in enumerate(zip(tiles, labels, strict=True)):
        x = padding + (index % columns) * cell_width
        y = padding + (index // columns) * cell_height
        sheet.paste(tile.resize((tile_size, tile_size), Image.LANCZOS), (x, y))
        draw.text((x + 2, y + tile_size + 6), label, fill=(226, 232, 240), font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
