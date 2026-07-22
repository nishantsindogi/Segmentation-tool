import os
import cv2
import numpy as np
from ultralytics import YOLO
import random

def generate_random_color():
    return [random.randint(0, 255) for _ in range(3)]

def generate_instance_outputs(input_folder, output_img_folder, output_lbl_folder, model):
    os.makedirs(output_img_folder, exist_ok=True)
    os.makedirs(output_lbl_folder, exist_ok=True)

    image_files = [f for f in os.listdir(input_folder)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    for image_file in image_files:
        image_path = os.path.join(input_folder, image_file)
        image = cv2.imread(image_path)
        height, width, _ = image.shape

        # Run YOLOv8 model
        results = model(image_path)[0]

        # Prepare blank canvas for labels (colored masks)
        mask_image = np.zeros((height, width, 3), dtype=np.uint8)
        overlay_image = image.copy()

        filename = os.path.splitext(image_file)[0]
        label_txt_path = os.path.join(output_lbl_folder, f"{filename}.txt")
        label_txt_file = open(label_txt_path, "w")

        instance_count = 0
        for i, mask in enumerate(results.masks.data if results.masks else []):
            mask_resized = cv2.resize(mask.cpu().numpy(), (width, height), interpolation=cv2.INTER_NEAREST)
            mask_bin = (mask_resized > 0.5).astype(np.uint8)
            mask_indices = mask_bin.astype(bool)

            color = [random.randint(0, 255) for _ in range(3)]
            mask_image[mask_indices] = color

            for c in range(3):
                overlay_image[:, :, c] = np.where(mask_indices,
                                                  0.6 * image[:, :, c] + 0.4 * color[c],
                                                  overlay_image[:, :, c])

            # Get class id and bounding box
            class_id = int(results.boxes.cls[i].item())
            box = results.boxes.xywh[i].cpu().numpy()  # [x_center, y_center, width, height]
            label_txt_file.write(f"{class_id} {box[0]/width:.6f} {box[1]/height:.6f} {box[2]/width:.6f} {box[3]/height:.6f}\n")

            instance_count += 1

        label_txt_file.close()

        # Save images
        cv2.imwrite(os.path.join(output_lbl_folder, filename + "_instances.png"), mask_image)
        cv2.imwrite(os.path.join(output_img_folder, filename + "_overlay.png"), overlay_image)
        print(f"[✓] Processed {image_file} → {instance_count} instances")


def run_instance_segmentation(input_folder):
    model = YOLO("yolov8n-seg.pt")  # Change to yolov8s/m/l/x-seg.pt as needed
    generate_instance_outputs(
        input_folder=input_folder,
        output_img_folder="instance_img",
        output_lbl_folder="instance_lbl",
        model=model
    )
 