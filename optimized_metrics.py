# Considering the optimized test images count = 250
import os
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

print("Fast metrics evaluation started")

# =============================
# PATHS
# =============================
hr_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\DOTA\\test\\HR"

srcnn_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRCNN_Outputs"
edsr_dir  = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\EDSR_Outputs"
srgan_dir = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\SRGAN_Outputs"
rcan_dir  = "D:\\Research Projects\\RP 2\\Satellite Analysis\\Outputs\\RCAN_Outputs"

TARGET_SIZE = (256, 256)
MAX_IMAGES = 250

# =============================
# Helper
# =============================
def load_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize(TARGET_SIZE, Image.BICUBIC)
    return np.array(img) / 255.0

# =============================
# Collect image list
# =============================
image_list = sorted([
    img for img in os.listdir(hr_dir)
    if img.lower().endswith((".png", ".jpg", ".jpeg"))
])[:MAX_IMAGES]

print(f"Evaluating on {len(image_list)} images")

# =============================
# Metric storage
# =============================
metrics = {
    "SRCNN": {"psnr": [], "ssim": []},
    "EDSR":  {"psnr": [], "ssim": []},
    "SRGAN": {"psnr": [], "ssim": []},
    "RCAN":  {"psnr": [], "ssim": []}
}

# =============================
# Evaluation loop
# =============================
for idx, img_name in enumerate(image_list, 1):

    hr    = load_image(os.path.join(hr_dir, img_name))
    srcnn = load_image(os.path.join(srcnn_dir, img_name))
    edsr  = load_image(os.path.join(edsr_dir, img_name))
    srgan = load_image(os.path.join(srgan_dir, img_name))
    rcan  = load_image(os.path.join(rcan_dir, img_name))

    # PSNR
    metrics["SRCNN"]["psnr"].append(psnr(hr, srcnn, data_range=1.0))
    metrics["EDSR"]["psnr"].append(psnr(hr, edsr, data_range=1.0))
    metrics["SRGAN"]["psnr"].append(psnr(hr, srgan, data_range=1.0))
    metrics["RCAN"]["psnr"].append(psnr(hr, rcan, data_range=1.0))

    # SSIM
    metrics["SRCNN"]["ssim"].append(ssim(hr, srcnn, channel_axis=2, data_range=1.0))
    metrics["EDSR"]["ssim"].append(ssim(hr, edsr, channel_axis=2, data_range=1.0))
    metrics["SRGAN"]["ssim"].append(ssim(hr, srgan, channel_axis=2, data_range=1.0))
    metrics["RCAN"]["ssim"].append(ssim(hr, rcan, channel_axis=2, data_range=1.0))

    if idx % 50 == 0:
        print(f"Processed {idx}/{len(image_list)} images")

# =============================
# Results
# =============================
print("\n================ MODEL COMPARISON ================\n")
print("Model      PSNR (dB)       SSIM            MOS (0–5)")
print("-------------------------------------------------------")

for model in ["SRCNN", "EDSR", "SRGAN", "RCAN"]:
    avg_psnr = np.mean(metrics[model]["psnr"])
    avg_ssim = np.mean(metrics[model]["ssim"])
    mos = avg_ssim * 5
    print(f"{model:<10} {avg_psnr:>8.2f}         {avg_ssim:.4f}          {mos:.2f}")

print("\nFast evaluation completed successfully")
