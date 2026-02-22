# -----------------------------------
# -----------------------------------
# Batch EDSR Test Code
# -----------------------------------
# -----------------------------------
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

print("EDSR testing started")

# =============================
# PATHS
# =============================
test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR"
output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\EDSR_Outputs"
model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\edsr_model.pth"

os.makedirs(output_dir, exist_ok=True)

# =============================
# Residual Block
# =============================
class ResBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        res = self.relu(self.conv1(x))
        res = self.conv2(res)
        return x + res


# =============================
# EDSR Model (match training)
# =============================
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
# Load Model
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EDSR().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

print("EDSR model loaded on", device)

# =============================
# Transform (same as SRCNN)
# =============================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# =============================
# Super-resolution on test images
# =============================
count = 0

for img_name in os.listdir(test_lr):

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

print(f"EDSR super-resolution completed for {count} images")
print("Output saved in:", output_dir)



































# import torch
# import torch.nn as nn
# from torchvision import transforms
# from PIL import Image
# import os

# print("EDSR testing started")

# # =============================
# # PATHS (MATCH YOUR STRUCTURE)
# # =============================
# test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR"
# output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\EDSR_Output_Samples"
# model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\edsr_model.pth"

# os.makedirs(output_dir, exist_ok=True)

# # =============================
# # Residual Block
# # =============================
# class ResBlock(nn.Module):
#     def __init__(self, channels=64):
#         super().__init__()
#         self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

#     def forward(self, x):
#         res = self.conv1(x)
#         res = self.relu(res)
#         res = self.conv2(res)
#         return x + res


# # =============================
# # EDSR MODEL (MATCHING TRAINING)
# # =============================
# class EDSR(nn.Module):
#     def __init__(self, num_blocks=8):
#         super().__init__()
#         self.head = nn.Conv2d(3, 64, 3, padding=1)
#         self.body = nn.Sequential(*[ResBlock(64) for _ in range(num_blocks)])
#         self.tail = nn.Conv2d(64, 3, 3, padding=1)

#     def forward(self, x):
#         x = self.head(x)
#         res = self.body(x)
#         x = x + res
#         x = self.tail(x)
#         return x


# # =============================
# # LOAD MODEL
# # =============================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = EDSR().to(device)

# model.load_state_dict(torch.load(model_path, map_location=device))
# model.eval()

# print("EDSR model loaded on", device)

# # =============================
# # TRANSFORM
# # =============================
# transform = transforms.Compose([
#     transforms.Resize((256, 256)),
#     transforms.ToTensor()
# ])

# # =============================
# # SUPER-RESOLVE ALL TEST IMAGES
# # =============================
# count = 0

# for img_name in os.listdir(test_lr):

#     if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
#         continue

#     img_path = os.path.join(test_lr, img_name)
#     img = Image.open(img_path).convert("RGB")

#     lr_tensor = transform(img).unsqueeze(0).to(device)

#     with torch.no_grad():
#         sr_tensor = model(lr_tensor)

#     sr_img = transforms.ToPILImage()(
#         sr_tensor.squeeze(0).cpu().clamp(0, 1)
#     )

#     sr_img.save(os.path.join(output_dir, img_name))
#     count += 1

# print(f"EDSR super-resolution completed for {count} images")
# print("Output saved in:", output_dir)


# -----------------------------------
# -----------------------------------
# EDSR Test Code for Single Image
# -----------------------------------
# -----------------------------------

# import torch
# import torch.nn as nn
# from torchvision import transforms
# from PIL import Image
# import os

# print("EDSR single-image testing started")

# # =============================
# # PATHS (ONE IMAGE)
# # =============================
# test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR\\P0006.png"
# output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\EDSR_Output_Samples"
# model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\edsr_model.pth"

# os.makedirs(output_dir, exist_ok=True)

# # =============================
# # Residual Block
# # =============================
# class ResBlock(nn.Module):
#     def __init__(self, channels=64):
#         super().__init__()
#         self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

#     def forward(self, x):
#         res = self.conv1(x)
#         res = self.relu(res)
#         res = self.conv2(res)
#         return x + res

# # =============================
# # EDSR MODEL (MATCHING TRAINING)
# # =============================
# class EDSR(nn.Module):
#     def __init__(self, num_blocks=8):
#         super().__init__()
#         self.head = nn.Conv2d(3, 64, 3, padding=1)
#         self.body = nn.Sequential(*[ResBlock(64) for _ in range(num_blocks)])
#         self.tail = nn.Conv2d(64, 3, 3, padding=1)

#     def forward(self, x):
#         x = self.head(x)
#         res = self.body(x)
#         x = x + res
#         x = self.tail(x)
#         return x

# # =============================
# # LOAD MODEL
# # =============================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = EDSR().to(device)
# model.load_state_dict(torch.load(model_path, map_location=device))
# model.eval()

# print("EDSR model loaded on", device)

# # =============================
# # TRANSFORM
# # =============================
# transform = transforms.Compose([
#     transforms.Resize((256, 256)),
#     transforms.ToTensor()
# ])

# # =============================
# # SUPER-RESOLUTION (ONE IMAGE)
# # =============================
# print("Processing image:", test_lr)

# img = Image.open(test_lr).convert("RGB")
# lr_tensor = transform(img).unsqueeze(0).to(device)

# with torch.no_grad():
#     sr_tensor = model(lr_tensor)

# sr_img = transforms.ToPILImage()(
#     sr_tensor.squeeze(0).cpu().clamp(0, 1)
# )

# # Save output
# output_path = os.path.join(output_dir, "P0006_EDSR.png")
# sr_img.save(output_path)

# print("Saved super-resolved image at:", output_path)
# print("EDSR single-image super-resolution completed!")
