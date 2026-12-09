"""End-to-end RecycleVision inference pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml

from src.detector import WasteDetector
from src.classifier import EfficientNetClassifier
from src.preprocessing import extract_crop, letterbox
from src.rules import WasteRuleEngine


class RecycleVisionPipeline:
    def __init__(self, config_path: str = "configs/waste_config.yaml",
                 detector_path: str = "yolov8n.pt",
                 classifier_path: str | None = None,
                 framework: str = "pytorch",
                 detector_threshold: float = 0.25,
                 hazardous_threshold: float | None = None,
                 general_threshold: float | None = None,
                 device: str = "cpu"):
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.detector = WasteDetector(detector_path, confidence=detector_threshold, device=device)
        self.classifier = EfficientNetClassifier(
            self.config["classes"], framework=framework,
            model_path=classifier_path, device=device,
        )
        self.rules = WasteRuleEngine(self.config, hazardous_threshold, general_threshold)

    def predict(self, image_rgb: Any) -> dict:
        started = time.perf_counter()
        yolo_image, letterbox_info = letterbox(image_rgb, (640, 640))
        detections = self.detector.detect(yolo_image)

        box_crops = []
        valid_detections = []
        scale = letterbox_info["scale"]
        pad_x, pad_y = letterbox_info["pad_x"], letterbox_info["pad_y"]
        original_w, original_h = letterbox_info["original_size"]
        for detection in detections:
            bx1, by1, bx2, by2 = detection["box"]
            bx1 = max(pad_x, bx1)
            by1 = max(pad_y, by1)
            bx2 = min(pad_x + original_w * scale, bx2)
            by2 = min(pad_y + original_h * scale, by2)
            bx1 = int(round((bx1 - pad_x) / scale))
            bx2 = int(round((bx2 - pad_x) / scale))
            by1 = int(round((by1 - pad_y) / scale))
            by2 = int(round((by2 - pad_y) / scale))
            box = [bx1, by1, bx2, by2]
            try:
                crop = extract_crop(image_rgb, box, (224, 224))
            except ValueError:
                continue
            box_crops.append(crop)
            valid_detections.append({**detection, "box": box})

        if not valid_detections:
            valid_detections = [{"box": [0, 0, image_rgb.shape[1], image_rgb.shape[0]],
                                 "confidence": 1.0, "fallback": True}]
            box_crops = [extract_crop(
                image_rgb,
                valid_detections[0]["box"],
                (224, 224),
            )]

        predictions = self.classifier.predict(box_crops)
        combined = []
        for detection, prediction in zip(valid_detections, predictions):
            combined.append({**detection, **prediction})
        items = self.rules.apply(combined)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {"items": items, "latency_ms": elapsed_ms, "letterbox": letterbox_info}
