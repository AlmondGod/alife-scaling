"""Metrics adapted from SakanaAI/asal under the Apache License 2.0."""

import jax
import jax.numpy as jnp
from einops import repeat


def calc_supervised_target_score(z: jax.Array, z_txt: jax.Array) -> jax.Array:
    time_steps, text_steps = z.shape[0], z_txt.shape[0]
    if time_steps % text_steps:
        raise ValueError("trajectory length must be divisible by text prompt count")
    z_txt = repeat(z_txt, "t d -> (k t) d", k=time_steps // text_steps)
    kernel = z_txt @ z.T
    return -jnp.diag(kernel).mean()


def calc_supervised_target_softmax_score(
    z: jax.Array, z_txt: jax.Array, temperature_softmax: float = 0.01
) -> jax.Array:
    time_steps, text_steps = z.shape[0], z_txt.shape[0]
    if time_steps % text_steps:
        raise ValueError("trajectory length must be divisible by text prompt count")
    z_txt = repeat(z_txt, "t d -> (k t) d", k=time_steps // text_steps)
    kernel = z_txt @ z.T
    loss_image_to_text = -jnp.log(jnp.diag(jax.nn.softmax(kernel / temperature_softmax, axis=-1)))
    loss_text_to_image = -jnp.log(jnp.diag(jax.nn.softmax(kernel / temperature_softmax, axis=-2)))
    return (loss_image_to_text.mean() + loss_text_to_image.mean()) / 2


def calc_open_endedness_score(z: jax.Array) -> jax.Array:
    kernel = z @ z.T
    kernel = jnp.tril(kernel, k=-1)
    return kernel.max(axis=-1).mean()


def calc_illumination_score(zs: jax.Array) -> jax.Array:
    simulation_count = zs.shape[0]
    kernel = zs @ zs.T
    kernel = jnp.where(jnp.eye(simulation_count, dtype=bool), -jnp.inf, kernel)
    return kernel.max(axis=-1).mean()
