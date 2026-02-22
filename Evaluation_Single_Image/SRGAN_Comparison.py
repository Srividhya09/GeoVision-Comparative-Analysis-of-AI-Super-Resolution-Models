import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

print("SRGAN single-image comparison started")

# =============================
# PATHS (FIXED)
# =============================
lr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR\\P0016.png"
hr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\HR\\P0016.png"
model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\srgan_model.pth"

# =============================
# SRGAN GENERATOR (MATCH TRAINING)
# =============================
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self, num_blocks=5):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4),
            nn.PReLU()
        )

        self.body = nn.Sequential(
            *[ResidualBlock(64) for _ in range(num_blocks)]
        )

        self.tail = nn.Conv2d(64, 3, 9, padding=4)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        x = self.tail(x)
        return x

# =============================
# LOAD MODEL
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = Generator().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

print("SRGAN generator loaded successfully")

# =============================
# IMAGE TRANSFORM
# =============================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# =============================
# LOAD IMAGES
# =============================
lr_img = Image.open(lr_img_path).convert("RGB")
hr_img = Image.open(hr_img_path).convert("RGB")

lr_tensor = transform(lr_img).unsqueeze(0).to(device)

# =============================
# INFERENCE
# =============================
with torch.no_grad():
    sr_tensor = model(lr_tensor)

# =============================
# CONVERT TO DISPLAYABLE IMAGES
# =============================
lr_show = lr_img.resize((256, 256))
sr_show = transforms.ToPILImage()(
    sr_tensor.squeeze(0).cpu().clamp(0, 1)
)
hr_show = hr_img.resize((256, 256))

# =============================
# DISPLAY COMPARISON
# =============================
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(lr_show)
plt.title("LR (Input)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(sr_show)
plt.title("SRGAN Output")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(hr_show)
plt.title("HR (Ground Truth)")
plt.axis("off")

plt.tight_layout()
plt.show()

print("SRGAN comparison finished")
