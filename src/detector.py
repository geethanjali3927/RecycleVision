"""YOLOv8/YOLOv11 detector wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np


class WasteDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.25, device: str = "cpu"):
        from ultralytics import YOLO

        if not model_path or not Path(model_path).exists():
            # Allow the ultralytics package to resolve official model names.
            model_path = model_path or "yolov8n.pt"
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.device = device

    def detect(self, image_rgb: np.ndarray) -> List[Dict]:
        results = self.model.predict(
            source=image_rgb,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        detections: List[Dict] = []
        if not results:
            return detections
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            for box, score in zip(boxes, scores):
                if float(score) < self.confidence:
                    continue
                detections.append({
                    "box": [float(v) for v in box],
                    "confidence": float(score),
                })
        return detections
