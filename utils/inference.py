import torch
from torchvision import transforms
from PIL import Image
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

def generate_sr(model, img, save_path):
    img = transform(img).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        sr = model(img).clamp(0,1)
    sr_img = transforms.ToPILImage()(sr.squeeze().cpu())
    sr_img.save(save_path)
