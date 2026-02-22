import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

print("Comparison started")

# =============================
# PATHS (MATCH YOUR STRUCTURE)
# =============================
lr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR\\P0006.png"
hr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\HR\\P0006.png"

srcnn_model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\srcnn_model.pth"
edsr_model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\edsr_model.pth"


# =============================
# SRCNN MODEL
# =============================
class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, 5, padding=2)
        self.conv3 = nn.Conv2d(32, 3, 5, padding=2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.conv3(x)
        return x

# =============================
# EDSR MODEL (MATCHED)
# =============================
class ResBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        res = self.conv1(x)
        res = self.relu(res)
        res = self.conv2(res)
        return x + res


class EDSR(nn.Module):
    def __init__(self, num_blocks=8):
        super().__init__()
        self.head = nn.Conv2d(3, 64, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(64) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        x = self.tail(x)
        return x


# =============================
# LOAD MODELS
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

srcnn = SRCNN().to(device)
edsr = EDSR().to(device)

srcnn.load_state_dict(torch.load(srcnn_model_path, map_location=device))
edsr.load_state_dict(torch.load(edsr_model_path, map_location=device))

srcnn.eval()
edsr.eval()

print("Models loaded")

# =============================
# LOAD IMAGES
# =============================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

lr_img = Image.open(lr_img_path).convert("RGB")
hr_img = Image.open(hr_img_path).convert("RGB")

lr = transform(lr_img).unsqueeze(0).to(device)
hr = transform(hr_img)

# =============================
# RUN MODELS
# =============================
with torch.no_grad():
    sr_srcnn = srcnn(lr)
    sr_edsr = edsr(lr)

# =============================
# DISPLAY
# =============================
def show(t):
    return t.squeeze().permute(1, 2, 0).cpu().numpy()

plt.figure(figsize=(14, 6))

plt.subplot(1, 4, 1)
plt.title("Low Resolution")
plt.imshow(show(lr))
plt.axis("off")

plt.subplot(1, 4, 2)
plt.title("SRCNN")
plt.imshow(show(sr_srcnn))
plt.axis("off")

plt.subplot(1, 4, 3)
plt.title("EDSR")
plt.imshow(show(sr_edsr))
plt.axis("off")

plt.subplot(1, 4, 4)
plt.title("Ground Truth (HR)")
plt.imshow(hr.permute(1, 2, 0).numpy())
plt.axis("off")

plt.tight_layout()
plt.show()

print("Comparison finished")
