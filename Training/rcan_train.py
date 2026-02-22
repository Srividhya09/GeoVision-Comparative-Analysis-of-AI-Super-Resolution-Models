# import os
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torchvision import transforms
# from torch.utils.data import Dataset, DataLoader
# from PIL import Image

# # =============================
# # CONFIG
# # =============================
# LR_DIR = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\train\\LR"
# HR_DIR = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\train\\HR"

# BATCH_SIZE = 4
# EPOCHS = 50
# LR_RATE = 1e-4
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MODEL_SAVE_PATH = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\rcan_model.pth"

# # =============================
# # DATASET
# # =============================
# class SRDataset(Dataset):
#     def __init__(self, lr_dir, hr_dir):
#         self.lr_dir = lr_dir
#         self.hr_dir = hr_dir
#         self.images = os.listdir(lr_dir)

#         self.transform = transforms.Compose([
#             transforms.Resize((256, 256)),
#             transforms.ToTensor()
#         ])

#     def __len__(self):
#         return len(self.images)

#     def __getitem__(self, idx):
#         lr_path = os.path.join(self.lr_dir, self.images[idx])
#         hr_path = os.path.join(self.hr_dir, self.images[idx])

#         lr_img = Image.open(lr_path).convert("RGB")
#         hr_img = Image.open(hr_path).convert("RGB")

#         return self.transform(lr_img), self.transform(hr_img)

# # =============================
# # RCAN BLOCKS
# # =============================
# class CALayer(nn.Module):
#     def __init__(self, channel, reduction=16):
#         super().__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.conv = nn.Sequential(
#             nn.Conv2d(channel, channel // reduction, 1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channel // reduction, channel, 1),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         y = self.avg_pool(x)
#         y = self.conv(y)
#         return x * y


# class RCAB(nn.Module):
#     def __init__(self, channel):
#         super().__init__()
#         self.body = nn.Sequential(
#             nn.Conv2d(channel, channel, 3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channel, channel, 3, padding=1),
#             CALayer(channel)
#         )

#     def forward(self, x):
#         return x + self.body(x)


# class RCAN(nn.Module):
#     def __init__(self, num_blocks=10):
#         super().__init__()
#         self.head = nn.Conv2d(3, 64, 3, padding=1)
#         self.body = nn.Sequential(*[RCAB(64) for _ in range(num_blocks)])
#         self.tail = nn.Conv2d(64, 3, 3, padding=1)

#     def forward(self, x):
#         x = self.head(x)
#         res = self.body(x)
#         x = x + res
#         x = self.tail(x)
#         return x

# # =============================
# # TRAINING
# # =============================
# dataset = SRDataset(LR_DIR, HR_DIR)
# loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# model = RCAN().to(DEVICE)
# criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=LR_RATE)

# print("RCAN Training Started")

# for epoch in range(EPOCHS):
#     total_loss = 0
#     for lr, hr in loader:
#         lr = lr.to(DEVICE)
#         hr = hr.to(DEVICE)

#         sr = model(lr)
#         loss = criterion(sr, hr)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss/len(loader):.6f}")

# torch.save(model.state_dict(), MODEL_SAVE_PATH)
# print("RCAN model saved successfully")











import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
# =============================
# CONFIG
# =============================
LR_DIR = "/content/drive/MyDrive/train/LR"
HR_DIR = "/content/drive/MyDrive/train/HR"

BATCH_SIZE = 8
EPOCHS = 25
LR_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Save paths
DRIVE_MODEL_DIR = "/content/drive/MyDrive/models"
DRIVE_MODEL_PATH = f"{DRIVE_MODEL_DIR}/rcan_model.pth"
LOCAL_MODEL_PATH = "/content/rcan_model.pth"

os.makedirs(DRIVE_MODEL_DIR, exist_ok=True)

# =============================
# DATASET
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
        lr_img = Image.open(os.path.join(self.lr_dir, self.images[idx])).convert("RGB")
        hr_img = Image.open(os.path.join(self.hr_dir, self.images[idx])).convert("RGB")
        return self.transform(lr_img), self.transform(hr_img)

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
# TRAINING SETUP
# =============================
dataset = SRDataset(LR_DIR, HR_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                    num_workers=2, pin_memory=True)

model = RCAN().to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LR_RATE)

print(f"RCAN Training Started on {DEVICE}")
print(f"Total Images: {len(dataset)} | Batches/Epoch: {len(loader)}\n")

# =============================
# TRAINING LOOP
# =============================
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0

    progress = tqdm(loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
    for lr, hr in progress:
        lr, hr = lr.to(DEVICE), hr.to(DEVICE)

        sr = model(lr)
        loss = criterion(sr, hr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        progress.set_postfix(batch_loss=f"{loss.item():.6f}")

    print(f"Epoch [{epoch+1}] Avg Loss: {epoch_loss/len(loader):.6f}\n")

# =============================
# SAVE MODEL (DRIVE + DOWNLOAD)
# =============================
torch.save(model.state_dict(), DRIVE_MODEL_PATH)
# !cp "$DRIVE_MODEL_PATH" "$LOCAL_MODEL_PATH"

print("Model saved to Drive:", DRIVE_MODEL_PATH)
print("Model ready to download:", LOCAL_MODEL_PATH)
