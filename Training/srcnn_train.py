print("SRCNN script started")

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

print("Checking LR path:", train_lr)
print("Checking HR path:", train_hr)

# =============================
# Dataset class (FIXED SIZE)
# =============================
class SRDataset(Dataset):
    def __init__(self, lr_dir, hr_dir):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.images = sorted(os.listdir(lr_dir))

        self.lr_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        self.hr_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        lr_path = os.path.join(self.lr_dir, self.images[idx])
        hr_path = os.path.join(self.hr_dir, self.images[idx])

        lr_img = Image.open(lr_path).convert("RGB")
        hr_img = Image.open(hr_path).convert("RGB")

        lr_img = self.lr_transform(lr_img)
        hr_img = self.hr_transform(hr_img)

        return lr_img, hr_img

# =============================
# Dataset check
# =============================
print("LR images count:", len(os.listdir(train_lr)))
print("HR images count:", len(os.listdir(train_hr)))

dataset = SRDataset(train_lr, train_hr)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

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
# Training setup
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = SRCNN().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# =============================
# Training loop
# =============================
print("Starting training loop...")
epochs = 5

for epoch in range(epochs):
    total_loss = 0.0

    for lr_img, hr_img in loader:
        lr_img = lr_img.to(device)
        hr_img = hr_img.to(device)

        optimizer.zero_grad()
        output = model(lr_img)
        loss = criterion(output, hr_img)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.6f}")

# =============================
# Save model
# =============================
torch.save(model.state_dict(), "Models/srcnn_model.pth")
print("SRCNN training finished successfully and Model saved.")
