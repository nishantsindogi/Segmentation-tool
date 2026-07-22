import sys
import os
import shutil
from PIL import Image
from ultralytics import YOLO
from yolo_instance_segmentation import generate_instance_outputs

def run_semantic_segmentation(input_folder, output_folder, model_path="weights/best.pt"):
    model = YOLO(model_path)
    results = model(input_folder, save=True, hide_labels=True, show_boxes=False)

    predict_dir = None
    if os.path.exists("runs/segment"):
        subdirs = [d for d in os.listdir("runs/segment") if d.startswith("predict")]
        subdirs.sort(key=lambda x: os.path.getmtime(os.path.join("runs/segment", x)), reverse=True)
        if subdirs:
            predict_dir = os.path.join("runs/segment", subdirs[0])

    os.makedirs(output_folder, exist_ok=True)
    if predict_dir:
        for file in os.listdir(predict_dir):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                src = os.path.join(predict_dir, file)
                dst = os.path.join(output_folder, f"{os.path.splitext(file)[0]}.png")
                Image.open(src).save(dst, "PNG")
                print(f"Saved: {dst}")
    else:
        print("No predictions found.")

def run_instance_segmentation(input_folder, model_path="weights/best2.pt"):
    model = YOLO(model_path)
    generate_instance_outputs(
        input_folder=input_folder,
        output_img_folder="instance_img",
        output_lbl_folder="instance_lbl",
        model=model
    )

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python main1.py <input_folder> <mode> [<output_folder>]")
        print("mode: semantic / instance")
        sys.exit()

    input_folder = sys.argv[1]
    mode = sys.argv[2].lower()

    if mode == "semantic":
        output_folder = sys.argv[3] if len(sys.argv) > 3 else "output_semantic"
        run_semantic_segmentation(input_folder, output_folder)

    elif mode == "instance":
        run_instance_segmentation(input_folder)

    else:
        print("Invalid mode. Use 'semantic' or 'instance'.")
