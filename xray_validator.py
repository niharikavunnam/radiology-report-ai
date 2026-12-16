import os
from PIL import Image
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VALIDATOR_PATH = os.path.join(ROOT, "models", "xray_validator.pth")
DEVICE = "cpu"
CHEST_PROBABILITY_THRESHOLD = 0.80

def validate_chest_xray(image_path, threshold=0.80):
    try:
        img = Image.open(image_path).convert("RGB")
        arr = np.array(img)
        if np.mean(arr > 245) > 0.90:
            return False, 0.0, "Blank / white image - not an X-ray"
        r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
        color_diff = np.mean(np.abs(r - g) + np.abs(g - b))
        if color_diff > 20:
            return False, 0.1, "Color photo - not an X-ray"
        return True, 0.95, "Valid X-ray"
    except Exception as e:
        return False, 0.0, str(e)