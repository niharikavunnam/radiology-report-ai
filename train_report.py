"""
Fine-tune a visual-token-to-T5 report generator on IU/Open-I paired images.
Expected files (names may vary):
 data/iu/indiana_reports.csv
 data/iu/indiana_projections.csv
 data/iu/images/  (all extracted image files)

Run a small pipeline test:
 python train_report.py --epochs 1 --limit 100 --batch-size 2

Then increase epochs/batch size according to available GPU memory.
"""
import os, argparse
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput
from sklearn.model_selection import GroupShuffleSplit
from multimodal import ImageToT5, DEVICE, MODEL_NAME, CKPT

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data", "iu")
IMAGE_DIRS = [os.path.join(DATA_DIR, "images"),
              os.path.join(DATA_DIR, "images_normalized")]

def find_csv(candidates):
    for name in candidates:
        path = os.path.join(DATA_DIR, name)
        if os.path.exists(path):
            return path
    return None

def first_existing_image(filename):
    for folder in IMAGE_DIRS:
        path = os.path.join(folder, str(filename))
        if os.path.isfile(path):
            return path
    return None

def load_pairs(limit=None):
    reports_path = find_csv(["indiana_reports.csv", "reports.csv"])
    projections_path = find_csv(["indiana_projections.csv", "projections.csv"])
    if not reports_path or not projections_path:
        raise FileNotFoundError(
            "Expected indiana_reports.csv and indiana_projections.csv in data/iu/. "
            "Check the downloaded Kaggle dataset's actual filenames."
        )
    reports = pd.read_csv(reports_path)
    projections = pd.read_csv(projections_path)
    if "uid" not in reports or "uid" not in projections:
        raise ValueError("Both IU CSV files must contain a uid column.")
    if "filename" not in projections:
        raise ValueError("Projection CSV must contain a filename column.")
    # Prefer frontal images where projection labels are available.
    if "projection" in projections:
        frontal = projections[projections["projection"].astype(str).str.lower().str.contains("frontal|ap|pa", regex=True)]
        if len(frontal):
            projections = frontal
    pairs = projections.merge(reports, on="uid", how="inner")
    if "findings" not in pairs or "impression" not in pairs:
        raise ValueError("Report CSV needs findings and impression columns.")
    pairs["target_text"] = (
        "Findings: " + pairs["findings"].fillna("").astype(str)
        + " Impression: " + pairs["impression"].fillna("").astype(str)
    ).str.strip()
    pairs = pairs[pairs["target_text"].str.len() > 25].copy()
    pairs["image_path"] = pairs["filename"].apply(first_existing_image)
    pairs = pairs[pairs["image_path"].notna()].copy()
    if limit:
        pairs = pairs.head(limit)
    if pairs.empty:
        raise ValueError("No paired images found. Check image extraction and CSV filenames.")
    return pairs.reset_index(drop=True)

class IUDataset(Dataset):
    def __init__(self, frame, tokenizer):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        image = Image.open(row["image_path"]).convert("RGB")
        pixels = self.transform(image)
        tokens = self.tokenizer(
            str(row["target_text"]), max_length=160,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        labels = tokens.input_ids.squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return pixels, labels

def collate(batch):
    return torch.stack([x[0] for x in batch]), torch.stack([x[1] for x in batch])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    pairs = load_pairs(args.limit)
    # Keep all images from a study uid together in train or validation.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(splitter.split(pairs, groups=pairs["uid"]))
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    train_ds = IUDataset(pairs.iloc[train_idx], tokenizer)
    val_ds = IUDataset(pairs.iloc[val_idx], tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate)

    t5 = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
    image_model = ImageToT5(t5.config.d_model)
    # Initialize DenseNet with ImageNet weights, then train its visual encoder.
    pretrained = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    image_model.encoder.load_state_dict(pretrained.features.state_dict())
    del pretrained
    image_model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        list(image_model.parameters()) + list(t5.parameters()), lr=args.lr
    )

    for epoch in range(args.epochs):
        image_model.train(); t5.train()
        train_loss = 0.0
        for pixels, labels in train_loader:
            pixels, labels = pixels.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            visual = image_model(pixels)
            mask = torch.ones(visual.shape[:2], dtype=torch.long, device=DEVICE)
            enc = BaseModelOutput(last_hidden_state=visual)
            loss = t5(encoder_outputs=enc, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(image_model.parameters()) + list(t5.parameters()), 1.0
            )
            optimizer.step()
            train_loss += loss.item()

        image_model.eval(); t5.eval()
        val_loss = 0.0
        with torch.no_grad():
            for pixels, labels in val_loader:
                pixels, labels = pixels.to(DEVICE), labels.to(DEVICE)
                visual = image_model(pixels)
                mask = torch.ones(visual.shape[:2], dtype=torch.long, device=DEVICE)
                enc = BaseModelOutput(last_hidden_state=visual)
                val_loss += t5(encoder_outputs=enc, attention_mask=mask, labels=labels).loss.item()

        print(f"Epoch {epoch+1}/{args.epochs} "
              f"train_loss={train_loss/max(1,len(train_loader)):.4f} "
              f"val_loss={val_loss/max(1,len(val_loader)):.4f}")

    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({
        "image_model": image_model.cpu().state_dict(),
        "t5_model": t5.cpu().state_dict(),
        "model_name": MODEL_NAME
    }, CKPT)
    print(f"Saved multimodal report model: {CKPT}")

if __name__ == "__main__":
    main()
