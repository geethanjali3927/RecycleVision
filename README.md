# RecycleVision – Intelligent Waste Sorting

RecycleVision is a two-stage waste triage pipeline using YOLO object detection and EfficientNet classification. It maps 11 NexTech14 waste classes into Hazardous, Organic, and Recyclable streams and applies confidence and contamination rules.

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Dataset preparation

Place NexTech14 under `data/nextech14_raw/<class-name>` and run:

```powershell
python data/prepare_nexTech14.py data/nextech14_raw --output-dir data/nextech14
```

The configured 11 class folders must exactly match `configs/waste_config.yaml`.

## Training

```powershell
python training/train_yolo.py --data data/nextech14.yaml --model yolo11n.pt
python training/train_efficientnet_pt.py --train-dir data/nextech14/train --val-dir data/nextech14/val
python training/train_efficientnet_tf.py --train-dir data/nextech14/train --val-dir data/nextech14/val
python training/evaluate_benchmark.py --test-dir data/nextech14/test --pt-model models/efficientnet_b0.pt --tf-model models/efficientnet_b0_tf
```

YOLO and EfficientNet checkpoints are optional. The UI reports a clear error when an explicitly selected checkpoint does not exist. Official YOLO model names may be downloaded by Ultralytics; PyTorch EfficientNet defaults to pretrained ImageNet weights.

## Tests

```powershell
python -m pytest tests/test_rules_and_pipeline.py -q
```
