from PIL import Image
import numpy as np
VALIDATOR_PATH = None

def validate_chest_xray(image_path, threshold=0.50):
    try:
        img = Image.open(image_path).convert("RGB")
    except:
        return False, 0.0, "Could not read image"

    arr = np.array(img)
    gray = np.array(img.convert("L"))
    h, w = gray.shape

    # 1. Screenshot / Color check - Real X-ray almost gray ye
    # R,G,B madhya difference ekkuva unte colorful screenshot
    r = arr[:, :, 0].astype(float)
    g = arr[:, :, 1].astype(float)
    b = arr[:, :, 2].astype(float)
    color_diff = (abs(r-g).mean() + abs(g-b).mean() + abs(r-b).mean()) / 3
    if color_diff > 12:
        return False, 0.0, "Not an X-ray - Colorful image / screenshot"

    # 2. Text / UI check - Edges ekkuva unte screenshot
    gx = np.abs(np.diff(gray.astype(float), axis=1)).mean()
    gy = np.abs(np.diff(gray.astype(float), axis=0)).mean()
    edge_score = (gx + gy) / 2
    if edge_score > 18:
        return False, 0.0, "Not an X-ray - Screenshot / text image"

    # 3. White paper / blank check
    mean_val = gray.mean()
    std_val = gray.std()
    if mean_val > 200 and std_val < 30:
        return False, 0.0, "Not an X-ray - Blank / white image"

    # 4. Brightness check
    if mean_val < 15 or mean_val > 230:
        return False, 0.0, "Not an X-ray - Invalid brightness"

    # 5. Low contrast check
    if std_val < 25:
        return False, 0.0, "Not an X-ray - Low contrast"

    return True, 0.85, "Valid X-ray"