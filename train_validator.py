# Train X-ray vs Not-X-ray validator
import glob
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import models, transforms, datasets

device = "cuda" if torch.cuda.is_available() else "cpu"

tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

class XrayDataset(Dataset):
    def __init__(self, files):
        self.files = files
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return tf(img), 1

class NotXrayDataset(Dataset):
    def __init__(self):
        self.ds = datasets.CIFAR10(root="./data", train=True, download=True)
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        img, _ = self.ds[i]
        return tf(img), 0

xray_files = glob.glob("data/nih/images/*.png")[:2000] + glob.glob("data/nih/images/*.jpg")[:2000]
print("X-ray count:", len(xray_files))

train_ds = ConcatDataset([XrayDataset(xray_files[:1500]), NotXrayDataset()])
loader = DataLoader(train_ds, batch_size=16, shuffle=True)

model = models.densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, 2)
model = model.to(device)

opt = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(3):
    model.train()
    total, correct = 0, 0
    for x, y in loader:
        if total > 1500: break
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
        total += len(y)
        correct += (out.argmax(1)==y).sum().item()
    print(f"Epoch {epoch} Acc: {correct/total:.2f}")

torch.save(model.state_dict(), "xray_validator.pth")
print("Saved xray_validator.pth")
