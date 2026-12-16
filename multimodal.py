"""DenseNet visual tokens + T5 report generator for research use."""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(ROOT, "models", "iu_t5_multimodal.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "t5-small"

class ImageToT5(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.encoder = models.densenet121(weights=None).features
        self.projection = nn.Conv2d(1024, d_model, kernel_size=1)

    def forward(self, pixel_values):
        feature_map = self.encoder(pixel_values)
        feature_map = F.relu(feature_map, inplace=False)
        visual = self.projection(feature_map)
        visual = visual.flatten(2).transpose(1, 2)  # batch, visual tokens, d_model
        return visual

def image_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

def load_multimodal():
    if not os.path.exists(CKPT):
        return None, None
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    t5 = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    image_model = ImageToT5(t5.config.d_model)
    state = torch.load(CKPT, map_location="cpu")
    image_model.load_state_dict(state["image_model"])
    t5.load_state_dict(state["t5_model"])
    image_model.to(DEVICE).eval()
    t5.to(DEVICE).eval()
    return (image_model, t5, tokenizer), image_transform()

def generate_report(image_path, max_new_tokens=160):
    loaded, transform = load_multimodal()
    if loaded is None:
        return None
    image_model, t5, tokenizer = loaded
    image = Image.open(image_path).convert("RGB")
    pixels = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        visual_tokens = image_model(pixels)
        mask = torch.ones(visual_tokens.shape[:2], dtype=torch.long, device=DEVICE)
        encoder_outputs = BaseModelOutput(last_hidden_state=visual_tokens)
        output_ids = t5.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            num_beams=3,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
