import argparse
import os
import cv2
import numpy as np
from ultralytics import YOLO

# Argument parser
parser = argparse.ArgumentParser(description="YOLOv11 Instance Segmentation")
parser.add_argument("--input_folder", type=str, required=True, help="Path to input images")
parser.add_argument("--output_image_folder", type=str, required=True, help="Where to save tinted overlay images")
parser.add_argument("--output_label_folder", type=str, required=True, help="Where to save YOLO .txt labels")
args = parser.parse_args()

# Load model
model_path = r'weights/best2.pt'
model = YOLO(model_path)

# Create output directories if not exist
os.makedirs(args.output_image_folder, exist_ok=True)
os.makedirs(args.output_label_folder, exist_ok=True)

# Predict on input images with a valid imgsz (e.g., 640)
results = model.predict(source=args.input_folder, imgsz=640, conf=0.5)

for result in results:
    img_path = result.path
    image_name = os.path.basename(img_path)
    image = cv2.imread(img_path)
    h, w = image.shape[:2]

    # Blank image for masks only (black background)
    mask_output = np.zeros_like(image)

    label_lines = []

    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()  # masks at model size (e.g. 640x640)
        boxes = result.boxes.xywh.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for instance_id, (mask, box, cls) in enumerate(zip(masks, boxes, classes)):
            # Resize mask from model size to original image size (w,h)
            mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_bin = (mask_resized > 0.5).astype(np.uint8) * 255

            # Generate random color for this instance mask
            color = np.random.randint(0, 255, (3,), dtype=np.uint8).tolist()

            # Find contours on resized binary mask
            contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Draw filled contours on the black mask_output
            cv2.drawContours(mask_output, contours, -1, color, thickness=cv2.FILLED)

            # Prepare YOLO format label line: class instance_id center_x center_y width height (normalized)
            x, y, bw, bh = box

            # Rescale box center and size from model scale to original image scale
            x_orig = (x / 640) * w
            y_orig = (y / 640) * h
            bw_orig = (bw / 640) * w
            bh_orig = (bh / 640) * h

            # Normalize relative to original image size
            label_line = f"{int(cls)} {instance_id} {x_orig / w:.6f} {y_orig / h:.6f} {bw_orig / w:.6f} {bh_orig / h:.6f}"
            label_lines.append(label_line)

    # Blend original image and mask_output to get tinted overlay
    alpha = 0.5  # Transparency factor (adjust as needed)
    overlayed_image = cv2.addWeighted(image, 1 - alpha, mask_output, alpha, 0)

    # Save only the tinted overlay image
    out_img_path = os.path.join(args.output_image_folder, image_name)
    cv2.imwrite(out_img_path, overlayed_image)

    # Save label file
    label_name = os.path.splitext(image_name)[0] + ".txt"
    out_label_path = os.path.join(args.output_label_folder, label_name)
    with open(out_label_path, "w") as f:
        for line in label_lines:
            f.write(line + "\n")

print("✅ Tinted instance segmentation masks saved successfully.")
