# ----------------------------------
# ----------------------------------
# Batch Test Code for SRCNN
# ----------------------------------
# ----------------------------------
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

print("SRCNN testing started")

# =============================
# Paths
# =============================
test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR"
output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRCNN_Outputs"
model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\srcnn_model.pth"

os.makedirs(output_dir, exist_ok=True)

# =============================
# SRCNN Model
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
# Load model
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SRCNN().to(device)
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

print(f"SRCNN super-resolution completed for {count} images")
print("Output saved in:", output_dir)



































# import torch
# import torch.nn as nn
# from torchvision import transforms
# from PIL import Image
# import os

# # =============================
# # Paths
# # =============================

# test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR"
# output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRCNN_Outputs"
# model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\srcnn_model.pth"



# os.makedirs(output_dir, exist_ok=True)

# # =============================
# # SRCNN Model
# # =============================
# class SRCNN(nn.Module):
#     def __init__(self):
#         super(SRCNN, self).__init__()
#         self.conv1 = nn.Conv2d(3, 64, 9, padding=4)
#         self.conv2 = nn.Conv2d(64, 32, 5, padding=2)
#         self.conv3 = nn.Conv2d(32, 3, 5, padding=2)

#     def forward(self, x):
#         x = torch.relu(self.conv1(x))
#         x = torch.relu(self.conv2(x))
#         x = self.conv3(x)
#         return x

# # =============================
# # Load model
# # =============================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = SRCNN().to(device)
# model.load_state_dict(torch.load(model_path, map_location=device))
# model.eval()

# transform = transforms.Compose([
#     transforms.Resize((256, 256)),
#     transforms.ToTensor()
# ])

# # =============================
# # Super-resolution on test images
# # =============================
# for img_name in os.listdir(test_lr):
#     img_path = os.path.join(test_lr, img_name)

#     img = Image.open(img_path).convert("RGB")
#     lr_tensor = transform(img).unsqueeze(0).to(device)

#     with torch.no_grad():
#         sr_tensor = model(lr_tensor)

#     sr_img = transforms.ToPILImage()(sr_tensor.squeeze(0).cpu().clamp(0, 1))
#     sr_img.save(os.path.join(output_dir, img_name))

# print("SRCNN super-resolution completed!")


# ----------------------------------
# ----------------------------------
# Single Image Test Code
# ----------------------------------
# ----------------------------------
# import torch
# import torch.nn as nn
# from torchvision import transforms
# from PIL import Image
# import os

# # =============================
# # Paths (ONE IMAGE)
# # =============================
# test_lr = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\LR\\P0006.png"
# output_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRCNN_Output_Samples"
# model_path = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Models\\srcnn_model.pth"

# os.makedirs(output_dir, exist_ok=True)

# # =============================
# # SRCNN Model
# # =============================
# class SRCNN(nn.Module):
#     def __init__(self):
#         super(SRCNN, self).__init__()
#         self.conv1 = nn.Conv2d(3, 64, 9, padding=4)
#         self.conv2 = nn.Conv2d(64, 32, 5, padding=2)
#         self.conv3 = nn.Conv2d(32, 3, 5, padding=2)

#     def forward(self, x):
#         x = torch.relu(self.conv1(x))
#         x = torch.relu(self.conv2(x))
#         x = self.conv3(x)
#         return x

# # =============================
# # Load model
# # =============================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = SRCNN().to(device)
# model.load_state_dict(torch.load(model_path, map_location=device))
# model.eval()

# # =============================
# # Image transform
# # =============================
# transform = transforms.Compose([
#     transforms.Resize((256, 256)),
#     transforms.ToTensor()
# ])

# # =============================
# # Super-resolution (ONE image)
# # =============================
# print("Processing image:", test_lr)

# img = Image.open(test_lr).convert("RGB")
# lr_tensor = transform(img).unsqueeze(0).to(device)

# with torch.no_grad():
#     sr_tensor = model(lr_tensor)

# sr_img = transforms.ToPILImage()(sr_tensor.squeeze(0).cpu().clamp(0, 1))

# # Save with new name
# output_path = os.path.join(output_dir, "P0006_SRCNN.png")
# sr_img.save(output_path)

# print("Saved super-resolved image at:", output_path)
# print("SRCNN super-resolution completed for single image!")
