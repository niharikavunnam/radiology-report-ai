"""Grad-CAM overlay for the top predicted DenseNet121 class."""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model import load_model, DEVICE, CLASSES

ROOT = os.path.dirname(os.path.abspath(__file__))
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def create_gradcam(image_path, output_path):
    model = load_model()

    activations, gradients = {}, {}
    target_layer = model.features.denseblock4.denselayer16.conv2
    def forward_hook(module, inp, out):
        activations["value"] = out
    def backward_hook(module, grad_in, grad_out):
        gradients["value"] = grad_out[0]
    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)

    image = Image.open(image_path).convert("RGB")
    x = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    model.zero_grad()
    logits = model(x)
    class_index = int(torch.sigmoid(logits)[0].argmax().item())
    logits[0, class_index].backward()

    acts = activations["value"]
    grads = gradients["value"]
    weights = grads.mean(dim=(2,3), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224,224), mode="bilinear", align_corners=False)
    cam = cam[0,0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    original = image.resize((224,224)).convert("RGB")
    heat = Image.fromarray(np.uint8(255 * cam)).convert("L").resize(original.size)
    heat_rgb = Image.new("RGB", original.size)
    heat_rgb_pixels = np.asarray(heat)
    heat_arr = np.zeros((224,224,3), dtype=np.uint8)
    heat_arr[:,:,0] = heat_rgb_pixels
    heat_rgb = Image.fromarray(heat_arr)
    overlay = Image.blend(original, heat_rgb, alpha=0.38)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    overlay.save(output_path)
    h1.remove(); h2.remove()
    return {"path": output_path, "class_name": CLASSES[class_index]}
