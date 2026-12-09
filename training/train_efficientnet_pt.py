"""Train EfficientNet-B0 in PyTorch with Macro-F1 and hazardous recall."""

import argparse
from pathlib import Path

import torch
import timm
import yaml
from sklearn.metrics import f1_score, recall_score
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--config", default="configs/waste_config.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", default="models/efficientnet_b0.pt")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    classes = config["classes"]
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_data = datasets.ImageFolder(args.train_dir, transform=transform)
    val_data = datasets.ImageFolder(args.val_dir, transform=transform)
    if train_data.classes != classes:
        raise ValueError(f"Directory class order {train_data.classes} does not match config order {classes}")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(classes)).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    hazardous_indices = {i for i, cls in enumerate(classes) if config["stream_mapping"][cls] == "Hazardous"}
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        all_labels, all_predictions = [], []
        with torch.inference_mode():
            for images, labels in val_loader:
                predictions = model(images.to(device)).argmax(1).cpu().tolist()
                all_predictions.extend(predictions)
                all_labels.extend(labels.tolist())
        macro_f1 = f1_score(all_labels, all_predictions, average="macro", zero_division=0)
        hazardous_recall = recall_score(
            [label in hazardous_indices for label in all_labels],
            [prediction in hazardous_indices for prediction in all_predictions],
            pos_label=True, zero_division=0,
        )
        print(f"epoch={epoch+1} macro_f1={macro_f1:.4f} hazardous_recall={hazardous_recall:.4f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "classes": classes}, output)


if __name__ == "__main__":
    main()
