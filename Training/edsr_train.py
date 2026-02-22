print("EDSR script started")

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
# EDSR Model (simplified)
# =============================
class ResidualBlock(nn.Module):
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
        self.body = nn.Sequential(
            *[ResidualBlock(64) for _ in range(8)]
        )
        self.tail = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        x = self.tail(x)
        return x

# =============================
# Training setup
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = EDSR().to(device)
criterion = nn.L1Loss()   # EDSR uses L1 loss
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# =============================
# Training
# =============================
epochs = 5

print("Starting EDSR training...")

for epoch in range(epochs):
    total_loss = 0
    for lr, hr in loader:
        lr, hr = lr.to(device), hr.to(device)

        optimizer.zero_grad()
        sr = model(lr)
        loss = criterion(sr, hr)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.6f}")

# =============================
# Save model
# =============================
torch.save(model.state_dict(), "Models/edsr_model.pth")
print("EDSR training finished")
