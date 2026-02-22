import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

print("RCAN testing started")

# =============================
# Paths
# =============================
test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR"
output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\RCAN_Outputs"
model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\rcan_model.pth"

os.makedirs(output_dir, exist_ok=True)

# =============================
# RCAN MODEL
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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RCAN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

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

    if not img_name.lower().endswith((".png", ".jpg", ".jpeg", ".tif")):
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

print(f"RCAN super-resolution completed for {count} images")
print("Output saved in:", output_dir)
