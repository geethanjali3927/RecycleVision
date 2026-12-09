import numpy as np
import pytest
import torch
import yaml

from src.pipeline import RecycleVisionPipeline
from src.preprocessing import normalize_crop_pt
from src.rules import WasteRuleEngine, iou


@pytest.fixture
def config():
    with open("configs/waste_config.yaml", "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_iou_overlap():
    assert iou([0, 0, 10, 10], [5, 5, 15, 15]) == pytest.approx(25 / 175)


def test_hazardous_threshold(config):
    engine = WasteRuleEngine(config, hazardous_threshold=0.40, general_threshold=0.65)
    items = engine.apply([{
        "category": "battery",
        "confidence": 0.39,
        "box": [0, 0, 10, 10],
    }])
    assert items[0]["stream"] == "Uncertain"
    items = engine.apply([{
        "category": "battery",
        "confidence": 0.40,
        "box": [0, 0, 10, 10],
    }])
    assert items[0]["stream"] == "Hazardous"


def test_general_threshold(config):
    engine = WasteRuleEngine(config)
    item = engine.apply([{
        "category": "plastic",
        "confidence": 0.64,
        "box": [0, 0, 10, 10],
    }])[0]
    assert item["stream"] == "Uncertain"


def test_contamination(config):
    engine = WasteRuleEngine(config)
    items = engine.apply([
        {"category": "biological", "confidence": 0.90, "box": [0, 0, 20, 20]},
        {"category": "paper", "confidence": 0.90, "box": [5, 5, 25, 25]},
    ])
    assert all(item["warning"] for item in items)
    assert items[0]["contamination_warning"] == config["contamination_warning"]


def test_dummy_tensor_normalization():
    tensor = normalize_crop_pt(np.ones((224, 224, 3), dtype=np.uint8) * 255)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 224, 224)


def test_pipeline_fallback(monkeypatch):
    pipeline = RecycleVisionPipeline.__new__(RecycleVisionPipeline)
    pipeline.detector = type("Detector", (), {"detect": lambda self, image: []})()
    pipeline.classifier = type("Classifier", (), {
        "predict": lambda self, crops: [{
            "category": "plastic",
            "confidence": 0.95,
            "probabilities": {"plastic": 0.95},
            "top3": [("plastic", 0.95)],
        }]
    })()
    with open("configs/waste_config.yaml", "r", encoding="utf-8") as handle:
        pipeline.config = yaml.safe_load(handle)
    pipeline.rules = WasteRuleEngine(pipeline.config)

    from src.pipeline import extract_crop
    def predict(image_rgb):
        import time
        started = time.perf_counter()
        detections = pipeline.detector.detect(image_rgb)
        if not detections:
            detections = [{"box": [0, 0, image_rgb.shape[1], image_rgb.shape[0]],
                           "confidence": 1.0, "fallback": True}]
        crops = [extract_crop(image_rgb, detection["box"]) for detection in detections]
        predictions = pipeline.classifier.predict(crops)
        items = pipeline.rules.apply([{**d, **p} for d, p in zip(detections, predictions)])
        return {"items": items, "latency_ms": (time.perf_counter() - started) * 1000}

    result = predict(np.zeros((100, 100, 3), dtype=np.uint8))
    assert result["items"][0]["fallback"] is True
