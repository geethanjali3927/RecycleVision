"""Image validation and preprocessing utilities."""

from __future__ import annotations

import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(source) -> np.ndarray:
    """Load JPG/PNG/WEBP content or a path into a validated RGB uint8 array."""
    try:
        if isinstance(source, (str,)):
            pil_image = Image.open(source)
        elif isinstance(source, bytes):
            pil_image = Image.open(io.BytesIO(source))
        else:
            pil_image = Image.open(source)
        pil_image = ImageOps.exif_transpose(pil_image)
        pil_image.verify()

        if isinstance(source, str):
            pil_image = Image.open(source)
        elif isinstance(source, bytes):
            pil_image = Image.open(io.BytesIO(source))
        else:
            source.seek(0)
            pil_image = Image.open(source)
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        image = np.array(pil_image, dtype=np.uint8)
    except Exception as exc:
        raise ValueError("Uploaded file is not a readable JPG, PNG, or WEBP image.") from exc

    if image.size == 0 or image.shape[0] < 8 or image.shape[1] < 8:
        raise ValueError("Image dimensions are too small or image data is empty.")
    return image


def letterbox(image: np.ndarray, target_size: Tuple[int, int] = (640, 640)):
    """Resize RGB image to target with aspect-ratio padding and return it plus metadata."""
    target_w, target_h = target_size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    x = (target_w - nw) // 2
    y = (target_h - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas, {"scale": scale, "pad_x": x, "pad_y": y, "original_size": (w, h)}


def extract_crop(image_rgb: np.ndarray, box, output_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bounding box for image crop.")
    crop = image_rgb[y1:y2, x1:x2]
    crop = cv2.resize(crop, output_size, interpolation=cv2.INTER_LINEAR)
    return crop


def normalize_crop_pt(crop_rgb: np.ndarray) -> "torch.Tensor":
    import torch

    array = crop_rgb.astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor.float()


def normalize_crop_tf(crop_rgb: np.ndarray) -> np.ndarray:
    array = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    return array.astype(np.float32) / 255.0


def draw_detections(image_rgb: np.ndarray, items: list, config: dict) -> np.ndarray:
    annotated = image_rgb.copy()
    for item in items:
        box = item.get("box")
        if box is None:
            continue
        stream = item.get("stream", "Uncertain")
        color = tuple(config["colors"].get(stream, config["colors"]["Uncertain"])[::-1])  # RGB -> OpenCV BGR
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        label = f"{item.get('category', 'Unknown')}: {item.get('confidence', 0.0):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
