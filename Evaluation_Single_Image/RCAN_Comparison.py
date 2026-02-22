import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# =============================
# Paths (CHANGE THESE)
# =============================
lr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR\\P0024.png"
hr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\HR\\P0024.png"
model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\rcan_model.pth"

# =============================
# RCAN MODEL (same as training)
# =============================
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.conv(self.avg_pool(x))

class RCAB(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channel, channel, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 3, padding=1),
            CALayer(channel)
        )

    def forward(self, x):
        return x + self.body(x)

class RCAN(nn.Module):
    def __init__(self, num_blocks=10):
        super().__init__()
        self.head = nn.Conv2d(3, 64, 3, padding=1)
        self.body = nn.Sequential(*[RCAB(64) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        return self.tail(x)

# =============================
# Load model
# =============================
device = torch.device("cpu")   # CPU is fine for testing
model = RCAN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# =============================
# Load images
# =============================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

lr_img = Image.open(lr_img_path).convert("RGB")
hr_img = Image.open(hr_img_path).convert("RGB")

lr_tensor = transform(lr_img).unsqueeze(0).to(device)

with torch.no_grad():
    sr_tensor = model(lr_tensor)

# Convert tensors to images
lr_show = lr_img.resize((256, 256))
sr_show = transforms.ToPILImage()(sr_tensor.squeeze(0).clamp(0, 1))
hr_show = hr_img.resize((256, 256))

# =============================
# Show comparison
# =============================
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(lr_show)
plt.title("LR (Input)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(sr_show)
plt.title("RCAN Output")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(hr_show)
plt.title("HR (Ground Truth)")
plt.axis("off")

plt.tight_layout()
plt.show()
