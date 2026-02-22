print("SRGAN script started")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

# =============================
# Paths
# =============================
train_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\train\\LR"
train_hr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\train\\HR"
save_path = "Models/srgan_model.pth"

# =============================
# Dataset
# =============================
class SRDataset(Dataset):
    def __init__(self, lr_dir, hr_dir):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.images = sorted(os.listdir(lr_dir))

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        lr = Image.open(os.path.join(self.lr_dir, self.images[idx])).convert("RGB")
        hr = Image.open(os.path.join(self.hr_dir, self.images[idx])).convert("RGB")
        return self.transform(lr), self.transform(hr)

print("LR images:", len(os.listdir(train_lr)))
print("HR images:", len(os.listdir(train_hr)))

dataset = SRDataset(train_lr, train_hr)
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# =============================
# Generator (SRResNet-style)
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
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4),
            nn.PReLU()
        )

        self.body = nn.Sequential(
            *[ResidualBlock(64) for _ in range(5)]  # lightweight
        )

        self.tail = nn.Conv2d(64, 3, 9, padding=4)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        x = self.tail(x)
        return x

# =============================
# Discriminator
# =============================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).view(-1)

# =============================
# Training setup
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

G = Generator().to(device)
D = Discriminator().to(device)

criterion_G = nn.L1Loss()
criterion_D = nn.BCELoss()

optimizer_G = optim.Adam(G.parameters(), lr=1e-4)
optimizer_D = optim.Adam(D.parameters(), lr=1e-4)

# =============================
# Training
# =============================
epochs = 10
print("Starting SRGAN training...")

for epoch in range(epochs):
    g_loss_total = 0
    d_loss_total = 0

    for lr, hr in loader:
        lr, hr = lr.to(device), hr.to(device)

        valid = torch.ones(lr.size(0), device=device)
        fake = torch.zeros(lr.size(0), device=device)

        # ------------------
        # Train Generator
        # ------------------
        optimizer_G.zero_grad()

        sr = G(lr)
        pred_fake = D(sr)

        pixel_loss = criterion_G(sr, hr)
        adv_loss = criterion_D(pred_fake, valid)

        g_loss = pixel_loss + 1e-3 * adv_loss
        g_loss.backward()
        optimizer_G.step()

        # ------------------
        # Train Discriminator
        # ------------------
        optimizer_D.zero_grad()

        pred_real = D(hr)
        pred_fake = D(sr.detach())

        real_loss = criterion_D(pred_real, valid)
        fake_loss = criterion_D(pred_fake, fake)

        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

        g_loss_total += g_loss.item()
        d_loss_total += d_loss.item()

    print(f"Epoch [{epoch+1}/{epochs}] | G Loss: {g_loss_total:.4f} | D Loss: {d_loss_total:.4f}")

# =============================
# Save Generator
# =============================
torch.save(G.state_dict(), save_path)
print("SRGAN training finished and model saved")
