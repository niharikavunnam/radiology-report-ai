"""Fail-closed chest-X-ray input validator backed by a separately trained model."""
import os
from threading import Lock

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.abspath(__file__))
VALIDATOR_PATH = os.path.join(ROOT, "models", "xray_validator.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CHEST_CLASSIFIER = None
_LOCK = Lock()
CHEST_PROBABILITY_THRESHOLD = 0.80

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _build_model():
    net = models.densenet121(weights=None)
    net.classifier = nn.Linear(net.classifier.in_features, 2)
    return net


def _load_classifier():
    global _CHEST_CLASSIFIER
    if _CHEST_CLASSIFIER is None:
        with _LOCK:
            if _CHEST_CLASSIFIER is None:
                if not os.path.isfile(VALIDATOR_PATH):
                    raise FileNotFoundError(
                        "Chest-image validation is not trained. Train it with labeled chest and "
                        "non-chest radiographs before using analysis."
                    )
                checkpoint = torch.load(VALIDATOR_PATH, map_location="cpu", weights_only=True)
                if checkpoint.get("classes") != ["chest_xray", "not_chest_xray"]:
                    raise ValueError("The chest-image validator checkpoint has invalid class labels.")
                net = _build_model()
                net.load_state_dict(checkpoint["state_dict"], strict=True)
                _CHEST_CLASSIFIER = net.to(DEVICE).eval()
    return _CHEST_CLASSIFIER


def validate_chest_xray(image_path):
    """Return (accepted, explanation); fail closed if no trained validator exists."""
    try:
        model = _load_classifier()
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            chest_probability = torch.softmax(model(tensor), dim=1)[0, 0].item()
    except FileNotFoundError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"Could not verify that this is a chest X-ray: {exc}"

    if chest_probability < CHEST_PROBABILITY_THRESHOLD:
        return False, (
            "This does not look like a chest X-ray, please upload a frontal chest X-ray. "
            f"Chest-image check score: {chest_probability * 100:.1f}%."
        )
    return True, None
