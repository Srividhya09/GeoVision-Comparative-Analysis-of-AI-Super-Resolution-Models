from PIL import Image
import os

print("Script started")

scale_factor = 4

base_path = "D:\Research Projects\RP 2\Satellite Analysis\DOTA"

for split in ["train", "val", "test"]:
    images_path = os.path.join(base_path, split, "images")
    hr_path = os.path.join(base_path, split, "HR")
    lr_path = os.path.join(base_path, split, "LR")

    print("Checking:", images_path)

    if not os.path.exists(images_path):
        print("Images folder NOT found:", images_path)
        continue

    os.makedirs(hr_path, exist_ok=True)
    os.makedirs(lr_path, exist_ok=True)

    for img_name in os.listdir(images_path):
        if img_name.lower().endswith((".png", ".jpg", ".jpeg")):
            img_path = os.path.join(images_path, img_name)
            img = Image.open(img_path)

            # Save HR
            img.save(os.path.join(hr_path, img_name))

            # Create LR
            w, h = img.size
            lr_img = img.resize((w//scale_factor, h//scale_factor), Image.BICUBIC)
            lr_img.save(os.path.join(lr_path, img_name))

print("Script finished successfully")
