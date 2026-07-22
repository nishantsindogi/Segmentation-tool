from ultralytics import YOLO
import os

# Path to your trained YOLOv11 model
model_path = 'runs/segment/yolov11_mapillary10/weights/best.pt'

# Root folder containing train, test, validation
dataset_root = '68kdata/images'

# Parent folders to process
parent_folders = ['validation']

for parent in parent_folders:
    parent_path = os.path.join(dataset_root, parent)
    output_project = f'{parent}_output'

    # Create output project folder if it doesn't exist
    os.makedirs(output_project, exist_ok=True)

    # Loop through batch folders
    for batch_folder in sorted(os.listdir(parent_path)):
        batch_path = os.path.join(parent_path, batch_folder)
        
        if os.path.isdir(batch_path):  # Ensure it's a folder
            output_name = batch_folder  # Save results under same batch name

            print(f"🔁 Reloading model for batch: {batch_folder}")
            model = YOLO(model_path)  # Reload model fresh

            print(f"🔍 Processing: {batch_path} ➜ {output_project}/{output_name}")

            results = model(
                source=batch_path,
                imgsz=640,
                save=True,
                save_txt=True,
                project=output_project,
                name=output_name,
                conf=0.5,
                batch=1  # Safe for low-memory GPU
                # No device specified — will auto-select GPU if available
            )

print("✅ All batches processed.")

