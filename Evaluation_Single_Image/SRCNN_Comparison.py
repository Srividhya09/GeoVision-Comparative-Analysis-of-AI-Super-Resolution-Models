import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# =============================
# Paths (CHANGE IMAGE NAME)
# =============================
lr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR\\P0006.png"
hr_img_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\HR\\P0006.png"
model_path = "D:\Research Projects\RP 2\Satellite Analysis\srcnn_model_old.pth"

# =============================
# SRCNN model
# =============================
class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, 9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, 5, padding=2)
        self.conv3 = nn.Conv2d(32, 3, 5, padding=2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.conv3(x)
        return x

# =============================
# Load model
# =============================
device = torch.device("cpu")
model = SRCNN().to(device)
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

lr_tensor = transform(lr_img).unsqueeze(0)

with torch.no_grad():
    sr_tensor = model(lr_tensor)

# Convert to images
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
plt.title("SRCNN Output")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(hr_show)
plt.title("HR (Ground Truth)")
plt.axis("off")

plt.tight_layout()
plt.show()
