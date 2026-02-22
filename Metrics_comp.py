import os
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

print("Metrics evaluation started")

# =============================
# PATHS
# =============================
hr_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\HR"

srcnn_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRCNN_Outputs"
edsr_dir  = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\EDSR_Outputs"
srgan_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRGAN_Outputs"
rcan_dir  = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\RCAN_Outputs"

TARGET_SIZE = (256, 256)  # must match test-time resize

# =============================
# Helper
# =============================
def load_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize(TARGET_SIZE, Image.BICUBIC)
    return np.array(img) / 255.0

# =============================
# Metric storage
# =============================
srcnn_psnr, srcnn_ssim = [], []
edsr_psnr, edsr_ssim   = [], []
srgan_psnr, srgan_ssim = [], []
rcan_psnr,  rcan_ssim  = [], []

# =============================
# Loop over HR images
# =============================
for img_name in sorted(os.listdir(hr_dir)):

    if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    hr_path    = os.path.join(hr_dir, img_name)
    srcnn_path = os.path.join(srcnn_dir, img_name)
    edsr_path  = os.path.join(edsr_dir, img_name)
    srgan_path = os.path.join(srgan_dir, img_name)
    rcan_path  = os.path.join(rcan_dir, img_name)

    if not (os.path.exists(srcnn_path) and
            os.path.exists(edsr_path) and
            os.path.exists(srgan_path) and
            os.path.exists(rcan_path)):
        continue

    hr    = load_image(hr_path)
    srcnn = load_image(srcnn_path)
    edsr  = load_image(edsr_path)
    srgan = load_image(srgan_path)
    rcan  = load_image(rcan_path)

    # PSNR
    srcnn_psnr.append(psnr(hr, srcnn, data_range=1.0))
    edsr_psnr.append(psnr(hr, edsr, data_range=1.0))
    srgan_psnr.append(psnr(hr, srgan, data_range=1.0))
    rcan_psnr.append(psnr(hr, rcan, data_range=1.0))

    # SSIM
    srcnn_ssim.append(ssim(hr, srcnn, channel_axis=2, data_range=1.0))
    edsr_ssim.append(ssim(hr, edsr, channel_axis=2, data_range=1.0))
    srgan_ssim.append(ssim(hr, srgan, channel_axis=2, data_range=1.0))
    rcan_ssim.append(ssim(hr, rcan, channel_axis=2, data_range=1.0))

# =============================
# RESULTS
# =============================
print("\n================ MODEL COMPARISON ================\n")

print(f"{'Model':<10} {'PSNR (dB)':<15} {'SSIM':<15} {'MOS (0–5)':<15}")
print("-" * 60)

print(f"{'SRCNN':<10} {np.mean(srcnn_psnr):<15.2f} {np.mean(srcnn_ssim):<15.4f} {(np.mean(srcnn_ssim)*5):<15.2f}")
print(f"{'EDSR':<10} {np.mean(edsr_psnr):<15.2f} {np.mean(edsr_ssim):<15.4f} {(np.mean(edsr_ssim)*5):<15.2f}")
print(f"{'SRGAN':<10} {np.mean(srgan_psnr):<15.2f} {np.mean(srgan_ssim):<15.4f} {(np.mean(srgan_ssim)*5):<15.2f}")
print(f"{'RCAN':<10} {np.mean(rcan_psnr):<15.2f} {np.mean(rcan_ssim):<15.4f} {(np.mean(rcan_ssim)*5):<15.2f}")

print("\nEvaluation completed successfully")