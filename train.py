"""
Train DenseNet121 on NIH ChestX-ray14 labels.

Expected data:
  data/nih/images/       extracted image files
  data/nih/Data_Entry_2017_v2020.csv
(or Data_Entry_2017.csv)

Run:
  python train.py --epochs 5 --batch-size 16

For a first smoke test:
  python train.py --epochs 1 --limit 500
"""
import os, argparse, ast
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from sklearn.model_selection import GroupShuffleSplit
from model import CLASSES, make_model, DEVICE, TRAINED_MODEL_PATH

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_CANDIDATES = [
    os.path.join(ROOT, "data", "nih", "Data_Entry_2017_v2020.csv"),
    os.path.join(ROOT, "data", "nih", "Data_Entry_2017.csv")
]
IMAGE_DIR = os.path.join(ROOT, "data", "nih", "images")

class NIHChestDataset(Dataset):
    def __init__(self, csv_path, limit=None):
        self.df = pd.read_csv(csv_path)
        if limit:
            self.df = self.df.head(limit)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = os.path.join(IMAGE_DIR, str(row["Image Index"]))
        image = Image.open(image_path).convert("RGB")
        labels = {label.replace("_", " ") for label in str(row["Finding Labels"]).split("|")}
        target = torch.tensor([1.0 if c in labels else 0.0 for c in CLASSES])
        return self.transform(image), target

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    csv_path = next((p for p in CSV_CANDIDATES if os.path.exists(p)), None)
    if not csv_path or not os.path.isdir(IMAGE_DIR):
        raise FileNotFoundError(
            "Place NIH CSV in data/nih/ and extracted PNG files in data/nih/images/."
        )

    dataset = NIHChestDataset(csv_path, args.limit)
    patient_ids = dataset.df["Image Index"].astype(str).map(lambda name: name.split("_")[0])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_indices, val_indices = next(
        splitter.split(range(len(dataset)), groups=patient_ids)
    )
    train_ds, val_ds = Subset(dataset, train_indices), Subset(dataset, val_indices)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=0)

    model = make_model(pretrained=True).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(DEVICE), targets.to(DEVICE)
                val_loss += criterion(model(images), targets).item()

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"train_loss={total_loss/len(train_loader):.4f} | "
              f"val_loss={val_loss/len(val_loader):.4f}")

    os.makedirs(os.path.dirname(TRAINED_MODEL_PATH), exist_ok=True)
    torch.save(model.cpu().state_dict(), TRAINED_MODEL_PATH)
    print(f"Saved trained weights to: {TRAINED_MODEL_PATH}")

if __name__ == "__main__":
    main()
