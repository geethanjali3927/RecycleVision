"""Dual-framework EfficientNet waste classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np


class EfficientNetClassifier:
    def __init__(self, classes: Iterable[str], framework: str = "pytorch",
                 model_path: str | None = None, device: str = "cpu"):
        self.classes = list(classes)
        self.framework = framework.lower()
        self.device = device
        self.model = None
        self._load(model_path)

    def _load(self, model_path: str | None) -> None:
        if model_path is not None and not Path(model_path).is_file():
            raise FileNotFoundError(f"Classifier checkpoint not found: {model_path}")

        if self.framework == "pytorch":
            import torch
            import timm

            self.model = timm.create_model(
                "efficientnet_b0",
                pretrained=model_path is None,
                num_classes=len(self.classes),
            )
            if model_path:
                checkpoint = torch.load(model_path, map_location=self.device)
                state = checkpoint.get("model_state", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                self.model.load_state_dict(state)
            self.model.to(self.device)
            self.model.eval()
        elif self.framework == "tensorflow":
            import tensorflow as tf
            from tensorflow import keras

            if model_path:
                self.model = keras.models.load_model(model_path)
            else:
                base = keras.applications.EfficientNetB0(
                    include_top=False, weights="imagenet", input_shape=(224, 224, 3),
                    pooling="avg",
                )
                inputs = keras.Input(shape=(224, 224, 3))
                x = tf.keras.applications.efficientnet.preprocess_input(inputs)
                outputs = keras.layers.Dense(len(self.classes), activation="softmax")(base(x))
                self.model = keras.Model(inputs, outputs)
                self.model.trainable = False
        else:
            raise ValueError("framework must be 'pytorch' or 'tensorflow'")

    def predict(self, crops: List[np.ndarray]) -> List[dict]:
        if not crops:
            return []
        if self.framework == "pytorch":
            import torch
            from src.preprocessing import normalize_crop_pt

            batch = torch.cat([normalize_crop_pt(crop) for crop in crops], dim=0).to(self.device)
            with torch.inference_mode():
                probabilities = torch.softmax(self.model(batch), dim=1).cpu().numpy()
        else:
            from src.preprocessing import normalize_crop_tf

            batch = np.stack([normalize_crop_tf(crop) for crop in crops], axis=0)
            probabilities = np.asarray(self.model.predict(batch, verbose=0))

        predictions = []
        for distribution in probabilities:
            order = np.argsort(distribution)[::-1]
            top = [(self.classes[int(i)], float(distribution[int(i)])) for i in order[:3]]
            predictions.append({
                "category": top[0][0],
                "confidence": top[0][1],
                "probabilities": {cls: float(prob) for cls, prob in zip(self.classes, distribution)},
                "top3": top,
            })
        return predictions
