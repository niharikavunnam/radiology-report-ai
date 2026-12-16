"""Train a chest-vs-other-image gate from curated, labeled images.

Expected folders:
  data/validator/chest_xray/       frontal chest radiographs
  data/validator/not_chest_xray/   limb/spine/dental radiographs and non-X-ray images

Do not use CIFAR or only natural photos as the negative class: include examples
of other body-part radiographs or they cannot be reliably rejected.
"""
import argparse
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from xray_validator import DEVICE, VALIDATOR_PATH

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data", "validator")
CLASS_NAMES = ["chest_xray", "not_chest_xray"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()

    if not 0.1 <= args.validation_fraction < 0.5:
        parser.error("--validation-fraction must be between 0.1 and 0.5")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    if dataset.classes != CLASS_NAMES:
        raise ValueError(
            f"Expected class folders {CLASS_NAMES}, found {dataset.classes}. "
            "Check folder names in data/validator/."
        )

    # Split each class independently to preserve representation in validation.
    by_class = {index: [] for index in range(len(CLASS_NAMES))}
    for index, (_, label) in enumerate(dataset.samples):
        by_class[label].append(index)
    train_indices, validation_indices = [], []
    random.seed(42)
    for class_index, indices in by_class.items():
        random.shuffle(indices)
        if len(indices) < 10:
            raise ValueError(
                f"Need at least 10 labeled examples for {CLASS_NAMES[class_index]}; "
                f"found {len(indices)}. Use a diverse, patient-separated dataset."
            )
        validation_count = max(1, int(len(indices) * args.validation_fraction))
        validation_indices.extend(indices[:validation_count])
        train_indices.extend(indices[validation_count:])

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    validation_loader = DataLoader(Subset(dataset, validation_indices), batch_size=args.batch_size,
                                   shuffle=False, num_workers=0)

    weights = models.DenseNet121_Weights.DEFAULT
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        train_total = train_correct = 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            train_total += labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()

        model.eval()
        validation_total = validation_correct = 0
        class_total = [0, 0]
        class_correct = [0, 0]
        with torch.inference_mode():
            for images, labels in validation_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                predicted = model(images).argmax(1)
                validation_total += labels.size(0)
                validation_correct += (predicted == labels).sum().item()
                for class_index in range(2):
                    class_total[class_index] += (labels == class_index).sum().item()
                    class_correct[class_index] += (
                        ((predicted == class_index) & (labels == class_index)).sum().item()
                    )
        per_class_recall = [
            class_correct[index] / max(class_total[index], 1) for index in range(2)
        ]
        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"train_accuracy={train_correct / max(train_total, 1):.3f} "
            f"validation_accuracy={validation_correct / max(validation_total, 1):.3f} "
            f"chest_recall={per_class_recall[0]:.3f} "
            f"other_recall={per_class_recall[1]:.3f}"
        )

    os.makedirs(os.path.dirname(VALIDATOR_PATH), exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "classes": CLASS_NAMES}, VALIDATOR_PATH)
    print(f"Saved image validator: {VALIDATOR_PATH}")
    print("Evaluate sensitivity/specificity on a separate held-out set before relying on this gate.")


if __name__ == "__main__":
    main()
