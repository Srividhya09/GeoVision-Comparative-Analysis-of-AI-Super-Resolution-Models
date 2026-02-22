# Which plot can be used to best visualize the metrics for all 4 models and the differentiation clearly?
# If u find well effective  plot, then give code to plot the best graph of all the models.
import matplotlib.pyplot as plt
import numpy as np

# =============================
# Metrics (from your results)
# =============================
models = ["SRCNN", "EDSR", "SRGAN", "RCAN"]

psnr = [35.29, 38.14, 35.00, 39.29]
ssim = [0.9589, 0.9722, 0.9652, 0.9747]
mos  = [4.79, 4.86, 4.83, 4.87]

# =============================
# Plot setup
# =============================
x = np.arange(len(models))
width = 0.25

plt.figure(figsize=(10, 6))

plt.bar(x - width, psnr, width, label="PSNR (dB)")
plt.bar(x, ssim, width, label="SSIM")
plt.bar(x + width, mos, width, label="MOS (0–5)")

# =============================
# Labels & styling
# =============================
plt.xlabel("Super-Resolution Models", fontsize=12)
plt.ylabel("Metric Value", fontsize=12)
plt.title("Quantitative Comparison of Super-Resolution Models", fontsize=14)

plt.xticks(x, models)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()
