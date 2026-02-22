import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# =============================
# PATHS (CHANGE IMAGE NAME ONLY)
# =============================
lr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR\\P0024.png"
hr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\HR\\P0024.png"

MODEL_PATHS = {
    "SRCNN": "Models/srcnn_model.pth",
    "EDSR":  "Models/edsr_model.pth",
    "SRGAN": "Models/srgan_model.pth",
    "RCAN":  "Models/rcan_model.pth"
}

device = torch.device("cpu")

# =============================
# TRANSFORM
# =============================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# =============================
# SRCNN (EXACT)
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
        return self.conv3(x)

# =============================
# EDSR (EXACT)
# =============================
class ResidualBlock_EDSR(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        res = self.relu(self.conv1(x))
        res = self.conv2(res)
        return x + res

class EDSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(3, 64, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock_EDSR(64) for _ in range(8)])
        self.tail = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        return self.tail(x)

# =============================
# SRGAN GENERATOR (EXACT)
# =============================
class ResidualBlock_SRGAN(nn.Module):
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
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4),
            nn.PReLU()
        )
        self.body = nn.Sequential(*[ResidualBlock_SRGAN(64) for _ in range(5)])
        self.tail = nn.Conv2d(64, 3, 9, padding=4)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        return self.tail(x)

# =============================
# RCAN (EXACT)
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
# LOAD IMAGE
# =============================
lr_img = Image.open(lr_img_path).convert("RGB")
hr_img = Image.open(hr_img_path).convert("RGB")

lr_tensor = transform(lr_img).unsqueeze(0)

# =============================
# LOAD MODELS
# =============================
models = {
    "SRCNN": SRCNN(),
    "EDSR": EDSR(),
    "SRGAN": Generator(),
    "RCAN": RCAN()
}

outputs = {}

for name, model in models.items():
    model.load_state_dict(torch.load(MODEL_PATHS[name], map_location=device))
    model.eval()
    with torch.no_grad():
        sr = model(lr_tensor)
    outputs[name] = transforms.ToPILImage()(sr.squeeze(0).clamp(0, 1))

# =============================
# DISPLAY RESULTS
# =============================
plt.figure(figsize=(18, 4))

titles = ["LR Input", "SRCNN", "EDSR", "SRGAN", "RCAN", "HR"]
images = [
    lr_img.resize((256, 256)),
    outputs["SRCNN"],
    outputs["EDSR"],
    outputs["SRGAN"],
    outputs["RCAN"],
    hr_img.resize((256, 256))
]

for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(1, 6, i + 1)
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()
