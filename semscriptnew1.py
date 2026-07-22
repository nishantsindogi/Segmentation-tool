import os
import json
import numpy as np
import cv2
from PIL import Image

config_path = "config_v2.0.json"

def extract_polygons_from_mask(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [contour.reshape(-1, 2) for contour in contours if len(contour) >= 3]

def convert_to_yolov8_format(image_id, label_array, config, output_dir, image_width, image_height):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{image_id}.txt"), 'w') as f:
        for label_id, label in enumerate(config['labels']):
            label_mask = (label_array == label_id).astype(np.uint8)
            polygons = extract_polygons_from_mask(label_mask)
            for polygon in polygons:
                norm_poly = [coord / image_width if i % 2 == 0 else coord / image_height for pt in polygon for i, coord in enumerate(pt)]
                f.write(f"{label_id} {' '.join(map(str, norm_poly))}\n")

def convert_folder(image_dir, label_dir, output_dir):
    with open(config_path) as f:
        config = json.load(f)

    for img_name in os.listdir(image_dir):
        if img_name.endswith(('.png', '.jpg')):
            base_name = os.path.splitext(img_name)[0]
            img_path = os.path.join(image_dir, img_name)
            label_path = os.path.join(label_dir, f"{base_name}.png")

            if not os.path.exists(label_path):
                print(f"Label missing for {img_name}, skipping.")
                continue

            img = Image.open(img_path)
            label_img = Image.open(label_path).convert('L')
            label_array = np.array(label_img)
            convert_to_yolov8_format(base_name, label_array, config, output_dir, *img.size)

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 4:
        print("Usage: python semscriptnew1.py <image_dir> <mask_dir> <output_labels_dir>")
        sys.exit(1)

    convert_folder(sys.argv[1], sys.argv[2], sys.argv[3])
    print("Semantic label conversion done.")
