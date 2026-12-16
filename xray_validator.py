import cv2
import numpy as np

def validate_chest_xray(image_path, threshold=0.50):
    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0, "Could not read image"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 1. Screenshot check - Color undhe reject
    # Real X-ray is almost fully gray, screenshot lo blue / colorful UI untundhi
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].mean()
    if saturation > 25:
        return False, 0.0, "Not an X-ray - Colorful image / screenshot"

    # 2. Text / UI check - Screenshot lo chala sharp edges untai
    edges = cv2.Canny(gray, 50, 150)
    edge_density = (edges > 0).mean()
    if edge_density > 0.12:
        return False, 0.0, "Not an X-ray - Screenshot / text image"

    # 3. White paper / blank check
    mean_val = gray.mean()
    std_val = gray.std()
    if mean_val > 200 and std_val < 30:
        return False, 0.0, "Not an X-ray - Blank / white image"

    # 4. Too dark / too bright check
    if mean_val < 15 or mean_val > 230:
        return False, 0.0, "Not an X-ray - Invalid brightness"

    # 5. Real X-ray lo center lo dark lungs untai, contrast untundhi
    if std_val < 25:
        return False, 0.0, "Not an X-ray - Low contrast"

    return True, 0.85, "Valid X-ray"