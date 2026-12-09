"""Waste stream mapping, confidence rules, and contamination detection."""

from __future__ import annotations

from typing import Dict, Iterable, List


def iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


class WasteRuleEngine:
    def __init__(self, config: dict, hazardous_threshold: float | None = None,
                 general_threshold: float | None = None):
        self.config = config
        thresholds = config["thresholds"]
        self.hazardous_threshold = hazardous_threshold if hazardous_threshold is not None else float(thresholds["hazardous"])
        self.general_threshold = general_threshold if general_threshold is not None else float(thresholds["general"])

    def apply(self, detections: Iterable[dict]) -> List[dict]:
        items = [dict(item) for item in detections]
        mapping = self.config["stream_mapping"]
        instructions = self.config["disposal_instructions"]

        for item in items:
            category = item["category"]
            confidence = float(item["confidence"])
            stream = mapping.get(category, "Hazardous")
            uncertain = False
            if stream == "Hazardous":
                uncertain = confidence < self.hazardous_threshold
            elif confidence < self.general_threshold:
                uncertain = True
            item["stream"] = "Uncertain" if uncertain else stream
            item["original_stream"] = stream
            item["uncertain"] = uncertain
            item["disposal_instructions"] = instructions.get(category, [
                "Use a local waste authority inspection service.",
                "Keep the item isolated until properly identified.",
            ])

        for i, item_a in enumerate(items):
            if item_a["original_stream"] != "Organic":
                continue
            for item_b in items[i + 1:]:
                if item_b["original_stream"] != "Recyclable":
                    continue
                if "box" in item_a and "box" in item_b:
                    overlap = iou(item_a["box"], item_b["box"])
                    if overlap > 0.0:
                        item_a["contamination_warning"] = self.config["contamination_warning"]
                        item_b["contamination_warning"] = self.config["contamination_warning"]
                        item_a["warning"] = True
                        item_b["warning"] = True
        for item in items:
            item.setdefault("warning", False)
            item.setdefault("contamination_warning", None)
        return items
