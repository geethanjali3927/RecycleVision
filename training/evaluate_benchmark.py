"""Benchmark and compare PyTorch EfficientNet against TensorFlow EfficientNet."""

import argparse
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import yaml

from src.classifier import EfficientNetClassifier
from src.preprocessing import load_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--pt-model")
    parser.add_argument("--tf-model")
    parser.add_argument("--config", default="configs/waste_config.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        classes = yaml.safe_load(handle)["classes"]

    samples = []
    labels = []
    for index, class_name in enumerate(classes):
        files = list((__import__("pathlib").Path(args.test_dir) / class_name).glob("*"))
        for file in files:
            if file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                samples.append(load_image(str(file)))
                labels.append(index)

    for framework, path in (("pytorch", args.pt_model), ("tensorflow", args.tf_model)):
        if not path:
            continue
        classifier = EfficientNetClassifier(classes, framework, path)
        predictions = []
        started = time.perf_counter()
        for image in samples:
            predictions.append(classes.index(classifier.predict([image])[0]["category"]))
        elapsed = (time.perf_counter() - started) * 1000.0
        print({
            "framework": framework,
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
            "latency_ms_per_image": elapsed / max(1, len(samples)),
        })


if __name__ == "__main__":
    main()
