from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from PIL import Image


class CLIPObserver:
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        batch_size: int = 16,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        try:
            from transformers import AutoProcessor, FlaxCLIPModel
        except ImportError as error:
            raise RuntimeError(
                "CLIP requires the optional dependencies: uv sync --extra clip"
            ) from error
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = FlaxCLIPModel.from_pretrained(model_name)
        self.batch_size = batch_size
        self.model_name = model_name

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        embeddings = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            inputs = self.processor(images=batch, return_tensors="np")
            features = self.model.get_image_features(
                pixel_values=jnp.asarray(inputs["pixel_values"])
            )
            features = features / jnp.maximum(
                jnp.linalg.norm(features, axis=-1, keepdims=True), 1e-12
            )
            embeddings.append(np.asarray(features))
        return np.concatenate(embeddings, axis=0)

    def embed_text(self, prompts: Sequence[str]) -> np.ndarray:
        inputs = self.processor(text=list(prompts), return_tensors="np", padding=True)
        features = self.model.get_text_features(
            input_ids=jnp.asarray(inputs["input_ids"]),
            attention_mask=jnp.asarray(inputs["attention_mask"]),
        )
        features = features / jnp.maximum(jnp.linalg.norm(features, axis=-1, keepdims=True), 1e-12)
        return np.asarray(features)
