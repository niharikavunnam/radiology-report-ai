"""CheXNet DenseNet121 inference for the educational chest-X-ray demo."""
import hashlib
import os
import tempfile
from threading import Lock
import urllib.request

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pth.tar")
TRAINED_MODEL_PATH = os.path.join(MODEL_DIR, "densenet121_chestxray.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None
_MODEL_LOCK = Lock()

# Pinned public CheXNet reimplementation checkpoint. It is the same 14-label
# ChestX-ray14 ordering used below. Verify the Git blob hash before torch.load.
CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/arnoweng/CheXNet/"
    "3d45ee77e2cfe6ec81bf1b87e2ed4e3fc10af6c1/model.pth.tar"
)
CHECKPOINT_GIT_SHA1 = "14922ae7de18767793f6ac85cf51df950327d96c"
CHECKPOINT_SIZE = 84164317

CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural Thickening", "Hernia",
]


def make_model(pretrained=False, chexnet_head=False):
    """Create a 14-output DenseNet121, optionally with the CheXNet sigmoid head."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    net = models.densenet121(weights=weights)
    classifier = nn.Linear(net.classifier.in_features, len(CLASSES))
    net.classifier = nn.Sequential(classifier, nn.Sigmoid()) if chexnet_head else classifier
    return net


def image_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.TenCrop(224),
        transforms.Lambda(lambda crops: torch.stack([
            transforms.ToTensor()(crop) for crop in crops
        ])),
        transforms.Lambda(lambda crops: torch.stack([
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])(crop)
            for crop in crops
        ])),
    ])


def _download_checkpoint():
    """Fetch the pinned checkpoint once, verifying it before it can be loaded."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix="chexnet-", suffix=".download", dir=MODEL_DIR)
    os.close(fd)
    try:
        digest = hashlib.sha1(f"blob {CHECKPOINT_SIZE}\0".encode("ascii"))
        downloaded_size = 0
        with urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as response, open(temp_path, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
                downloaded_size += len(chunk)
        if downloaded_size != CHECKPOINT_SIZE or digest.hexdigest() != CHECKPOINT_GIT_SHA1:
            raise RuntimeError("Downloaded CheXNet checkpoint did not pass its integrity check.")
        os.replace(temp_path, MODEL_PATH)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _checkpoint_state(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint does not contain a model state dictionary.")

    normalized = {}
    for key, value in checkpoint.items():
        key = key.removeprefix("module.").removeprefix("densenet121.")
        # The published checkpoint uses the legacy torchvision module names.
        for layer in ("norm", "conv"):
            key = key.replace(f".{layer}.1.", f".{layer}1.")
            key = key.replace(f".{layer}.2.", f".{layer}2.")
        normalized[key] = value
    return normalized


def load_model():
    """Load trained CheXNet weights, downloading them if no checkpoint exists."""
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                if not os.path.isfile(MODEL_PATH):
                    _download_checkpoint()

                model = make_model(pretrained=False, chexnet_head=True)
                checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
                incompatible = model.load_state_dict(_checkpoint_state(checkpoint), strict=False)
                missing = [key for key in incompatible.missing_keys
                           if not key.endswith("num_batches_tracked")]
                if missing or incompatible.unexpected_keys:
                    raise ValueError(
                        "Checkpoint architecture mismatch. "
                        f"Missing weights: {missing[:5]}; "
                        f"unexpected weights: {incompatible.unexpected_keys[:5]}"
                    )
                _MODEL = model.to(DEVICE).eval()
    return _MODEL


def predict_xray(image_path, threshold=0.20):
    """Return the three highest CheXNet scores and findings at the threshold."""
    try:
        model = load_model()
    except Exception as exc:
        return {
            "predictions": [],
            "findings": [],
            "model_loaded": False,
            "warning": (
                "The trained classifier could not be loaded, so this image was not analyzed. "
                "Check your internet connection and the models/model.pth.tar checkpoint. "
                f"Details: {exc}"
            ),
        }

    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        tensor = image_transform()(image).to(DEVICE)
        with torch.inference_mode():
            # The published CheXNet architecture includes sigmoid in its head.
            probabilities = model(tensor).mean(dim=0).cpu().tolist()
    except Exception as exc:
        return {
            "predictions": [],
            "findings": [],
            "model_loaded": True,
            "warning": f"The image could not be analyzed: {exc}",
        }

    ranked = sorted(
        ({"name": name, "score": float(score)} for name, score in zip(CLASSES, probabilities)),
        key=lambda item: item["score"],
        reverse=True,
    )
    predictions = [
        {
            "name": item["name"],
            "score": round(item["score"], 4),
            "above_threshold": item["score"] >= threshold,
        }
        for item in ranked[:3]
    ]
    findings = [item for item in predictions if item["score"] >= threshold]
    return {
        "predictions": predictions,
        "findings": findings,
        "model_loaded": True,
        "warning": (
            "Educational research output only. This model does not validate image type, "
            "view, image quality, or clinical significance."
        ),
    }