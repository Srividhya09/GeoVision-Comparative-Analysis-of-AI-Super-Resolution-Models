import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def compute_metrics(hr, sr):
    hr = np.array(hr) / 255.0
    sr = np.array(sr) / 255.0
    psnr = peak_signal_noise_ratio(hr, sr, data_range=1.0)
    ssim = structural_similarity(hr, sr, channel_axis=2, data_range=1.0)
    mos = ssim * 5
    return psnr, ssim, mos
