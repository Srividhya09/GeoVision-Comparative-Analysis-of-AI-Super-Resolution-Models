# ----------------------------------
# ----------------------------------
# Batch Test Code for SRGAN
# ----------------------------------
# ----------------------------------

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

print("SRGAN testing started")

# =============================
# Paths
# =============================
test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR"
output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRGAN_Outputs"
model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\srgan_model.pth"

os.makedirs(output_dir, exist_ok=True)

# =============================
# Generator Model (SAME as training)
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
# Load model
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = Generator(num_blocks=5).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

print("SRGAN model loaded successfully")

# =============================
# Transform
# =============================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# =============================
# Super-resolution on ALL test images
# =============================
count = 0

for img_name in sorted(os.listdir(test_lr)):

    if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    img_path = os.path.join(test_lr, img_name)
    img = Image.open(img_path).convert("RGB")

    lr_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        sr_tensor = model(lr_tensor)

    sr_img = transforms.ToPILImage()(
        sr_tensor.squeeze(0).cpu().clamp(0, 1)
    )

    sr_img.save(os.path.join(output_dir, img_name))
    count += 1

    if count % 50 == 0:
        print(f"Processed {count} images")

print(f"SRGAN super-resolution completed for {count} images")
print("Output saved in:", output_dir)
