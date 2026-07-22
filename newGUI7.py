import tkinter as tk
from tkinter import filedialog, messagebox, Scrollbar, Canvas
from PIL import Image, ImageTk, ImageDraw , ImageFont
import os
import subprocess
import random
import json
import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# === Folder Browsing ===
def browse_folder(folder_type):
    folder_path = filedialog.askdirectory(title="Select Folder")
    if not folder_path:
        return
    folder_mapping = {
        "images": path_label_1,
        "output": path_label_2,
        "yolo_labels": path_label_3,
        "instance_images": path_label_4,
        "instance_labels": path_label_5,
    }
    if folder_type in folder_mapping:
        folder_mapping[folder_type].config(text=folder_path)

# === Run External Script ===
def run_segmentation(script_path, args):
    python_executable = sys.executable
    if not os.path.isfile(script_path):
        messagebox.showerror("Error", f"Script not found:\n{script_path}")
        return
    try:
        subprocess.run([python_executable, script_path] + args, check=True)
        messagebox.showinfo("Success", f"{os.path.basename(script_path)} completed successfully!")
    except subprocess.CalledProcessError as e:
        messagebox.showerror("Script Error", f"Script execution failed:\n{e}")
    except Exception as e:
        messagebox.showerror("Error", f"Unexpected error:\n{e}")

# === Segmentation Triggers ===
def start_semantic():
    input_path = path_label_1.cget("text")
    output_path = path_label_2.cget("text")
    label_output_path = path_label_3.cget("text")
    if "No path" in input_path or "No path" in output_path or "No path" in label_output_path:
        messagebox.showwarning("Warning", "Please select all required folders.")
        return
    run_segmentation(os.path.join(BASE_DIR, "main1.py"), [input_path, "semantic", output_path])
    run_segmentation(os.path.join(BASE_DIR, "semscriptnew1.py"), [input_path, output_path, label_output_path])

def start_yoloseg_labels():
    input_path = path_label_1.cget("text")
    mask_path = path_label_2.cget("text")
    label_output_path = path_label_3.cget("text")
    if "No path" in input_path or "No path" in mask_path or "No path" in label_output_path:
        messagebox.showwarning("Warning", "Please select all folders.")
        return
    run_segmentation(os.path.join(BASE_DIR, "semscriptnew1.py"), [input_path, mask_path, label_output_path])

def start_instance_segmentation():
    input_path = path_label_1.cget("text")
    output_image_path = path_label_4.cget("text")
    label_output_path = path_label_5.cget("text")
    if "No path" in input_path or "No path" in output_image_path or "No path" in label_output_path:
        messagebox.showwarning("Warning", "Please select all required folders.")
        return
    run_segmentation(os.path.join(BASE_DIR, "main1.py"), [input_path, "instance", label_output_path])
    run_segmentation(os.path.join(BASE_DIR, "instance_script.py"), [input_path, output_image_path, label_output_path])

# === Polygon Labeling Tool ===
def open_labeling_tool(mode="semantic"):
    win = tk.Toplevel()
    win.title(f"{mode.title()} Labeling Tool")
    win.geometry("900x700")

    canvas = tk.Canvas(win, bg='white')
    canvas.pack(fill='both', expand=True)

    toolbar = tk.Frame(win)
    toolbar.pack()

    points = []
    polygons = []
    image = None
    tk_image = None
    image_path = None
    image_scale = 1.0

    class_colors = {}
    current_class = tk.StringVar()
    instance_counter = [1]  # mutable so it can be updated in nested scope

    predefined_classes = ["car", "person", "tree", "building", "road", "sky", "waterbody", "animal", "truck", "motorcycle"]
    selected_predefined = tk.StringVar(value=predefined_classes[0])

    def get_color(label):
        if label not in class_colors:
            class_colors[label] = "#{:06x}".format(random.randint(0, 0xFFFFFF))
        return class_colors[label]

    def load_image():
        nonlocal image, tk_image, image_path, image_scale
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if not path:
            return
        image_path = path
        image = Image.open(path).convert("RGB")
        canvas_width = canvas.winfo_width() or 800
        canvas_height = canvas.winfo_height() or 600
        img_w, img_h = image.size
        scale_w = canvas_width / img_w
        scale_h = canvas_height / img_h
        image_scale = min(scale_w, scale_h)
        resized = image.resize((int(img_w * image_scale), int(img_h * image_scale)), Image.LANCZOS)
        tk_image = ImageTk.PhotoImage(resized)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=tk_image)
        canvas.img_ref = tk_image
        redraw_all()

    def on_click(event):
        points.append((event.x, event.y))
        redraw_all()

    def finish_polygon():
        if len(points) > 2:
            if mode == "instance":
                label = f"ID_{instance_counter[0]}"
                instance_counter[0] += 1
            else:
                label = current_class.get().strip()
                if not label:
                    messagebox.showwarning("Warning", "Please enter a label before finishing the polygon.")
                    return
            polygons.append((points.copy(), label))
            points.clear()
            redraw_all()

    def undo():
        if points:
            points.pop()
            redraw_all()

    def redraw_all():
        canvas.delete("draw")
        for poly, label in polygons:
            color = get_color(label)
            for i in range(len(poly)):
                r = 3
                canvas.create_oval(poly[i][0] - r, poly[i][1] - r, poly[i][0] + r, poly[i][1] + r, fill=color, tags="draw")
                if i > 0:
                    canvas.create_line(poly[i - 1], poly[i], fill=color, tags="draw")
            canvas.create_line(poly[-1], poly[0], fill=color, tags="draw")
        for i in range(1, len(points)):
            canvas.create_line(points[i - 1], points[i], fill='yellow', tags="draw")

    def save_mask():
        if not polygons or image is None:
            messagebox.showwarning("Warning", "No polygons or image not loaded.")
            return

        width, height = image.size
        mask = Image.new("RGB", (width, height), (0, 0, 0))
        draw = ImageDraw.Draw(mask)
        overlay = image.copy()
        overlay_draw = ImageDraw.Draw(overlay)

        class_name_to_color = {}

        for i, (poly, label) in enumerate(polygons):
            img_coords = [(int(x / image_scale), int(y / image_scale)) for x, y in poly]
            color_hex = get_color(label)
            rgb = tuple(int(color_hex[i:i+2], 16) for i in (1, 3, 5))
            class_name_to_color[label] = rgb
            draw.polygon(img_coords, fill=rgb)
            overlay_draw.polygon(img_coords, outline=color_hex, width=2)

            # === Draw label text above the polygon ===
            if img_coords:
                xs, ys = zip(*img_coords)
                min_y = min(ys)
                min_y_indices = [i for i, y in enumerate(ys) if y == min_y]
                top_x = xs[min_y_indices[0]]
                try:
                    font = ImageFont.truetype("arialbd.ttf", 40)
                except Exception:
                    font = ImageFont.load_default()
                overlay_draw.text((top_x, min_y - 10), label, fill="purple", font=font)

        preview_win = tk.Toplevel()
        preview_win.title("Mask & Overlay Preview")

        scroll_canvas = tk.Canvas(preview_win)
        scroll_canvas.pack(side="left", fill="both", expand=True)

        scroll_y = tk.Scrollbar(preview_win, orient="vertical", command=scroll_canvas.yview)
        scroll_y.pack(side="right", fill="y")
        scroll_x = tk.Scrollbar(preview_win, orient="horizontal", command=scroll_canvas.xview)
        scroll_x.pack(side="bottom", fill="x")

        scroll_canvas.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        frame = tk.Frame(scroll_canvas)
        scroll_canvas.create_window((0, 0), window=frame, anchor="nw")

        def on_frame_configure(event):
            scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all"))

        frame.bind("<Configure>", on_frame_configure)

        mask_resized = mask.resize((int(width * image_scale), int(height * image_scale)), Image.NEAREST).convert("RGB")
        overlay_resized = overlay.resize((int(width * image_scale), int(height * image_scale)), Image.LANCZOS)

        tk_mask = ImageTk.PhotoImage(mask_resized)
        tk_overlay = ImageTk.PhotoImage(overlay_resized)

        tk.Label(frame, text="Mask (Colorful)").pack()
        tk.Label(frame, image=tk_mask).pack()
        tk.Label(frame, text="Overlay on Image").pack()
        tk.Label(frame, image=tk_overlay).pack()

        legend_text = "\n".join([f"{cls}: {col}" for cls, col in class_name_to_color.items()])
        tk.Label(frame, text="\nClass Color Legend:\n" + legend_text, justify="left", font=("Arial", 10, "bold")).pack()

        preview_win.tk_mask = tk_mask
        preview_win.tk_overlay = tk_overlay

        save_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png")])
        if save_path:
            mask.save(save_path)
            overlay_path = os.path.splitext(save_path)[0] + "_overlay.png"
            overlay.save(overlay_path)
            color_map_path = os.path.splitext(save_path)[0] + "_colormap.json"
            with open(color_map_path, "w") as f:
                json.dump(class_name_to_color, f, indent=2)
                coords_txt_path = os.path.splitext(save_path)[0] + "_polygons.txt"
                with open(coords_txt_path, "w") as f:
                    for poly, label in polygons:
                        img_coords = [(int(x / image_scale), int(y / image_scale)) for x, y in poly]
                        coord_str = ", ".join(f"({x}, {y})" for x, y in img_coords)
                        f.write(f"Label: {label}\n")
                        f.write(f"Coordinates: {coord_str}\n\n")
                        messagebox.showinfo("Saved", f"Mask, overlay, and color map saved:\n{save_path}\n{overlay_path}\n{color_map_path}")


    def set_from_dropdown(value):
        current_class.set(value)

    if mode == "semantic":
        tk.Label(toolbar, text="Class:").pack(side="left")
        dropdown = tk.OptionMenu(toolbar, selected_predefined, *predefined_classes, command=set_from_dropdown)
        dropdown.config(width=10)
        dropdown.pack(side="left")
        tk.Entry(toolbar, textvariable=current_class, width=15).pack(side="left")

    tk.Button(toolbar, text="Load Image", command=load_image).pack(side="left")
    tk.Button(toolbar, text="Undo Point", command=undo).pack(side="left")
    tk.Button(toolbar, text="Finish Polygon", command=finish_polygon).pack(side="left")
    tk.Button(toolbar, text="Save Mask", command=save_mask).pack(side="left")

    canvas.bind("<Button-1>", on_click)

# === GUI Setup ===
root = tk.Tk()
root.title("Segmentation Tool")
root.geometry("750x750")
root.resizable(False, False)
 
try:
    bg_image = Image.open(os.path.join(BASE_DIR, "background img.jpg"))
    bg_image = bg_image.crop((100, 0, bg_image.width - 100, bg_image.height))
    bg_image = bg_image.resize((750, 750), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_image)
    tk.Label(root, image=bg_photo).place(x=0, y=0, relwidth=1, relheight=1)
except Exception as e:
    print(f"Background image failed to load: {e}")

try:
    logo_img = Image.open(os.path.join(BASE_DIR, "tihan logo.png"))
    logo_img = logo_img.resize((180, 70), Image.LANCZOS)
    logo_photo = ImageTk.PhotoImage(logo_img)
    tk.Label(root, image=logo_photo, bg='white').place(x=0, y=0)
except Exception as e:
    print(f"Logo image failed to load: {e}")

tk.Label(root, text="Segmentation Tool", font=("Arial", 18, "bold"), bg="white").place(relx=0.5, y=70, anchor="center")

btn_spacing = 40
def label_at(row): return 100 + row * btn_spacing

btns = [
    ("Input Images Folder", "images", 1),
    ("Semantic Output Folder", "output", 2),
    ("YOLO Labels Output Folder", "yolo_labels", 3),
    ("Instance Images Folder", "instance_images", 4),
    ("Instance Labels Folder", "instance_labels", 5),
]

# Predefine path_label_1, path_label_2, etc. as None so they exist before use
path_label_1 = None
path_label_2 = None
path_label_3 = None
path_label_4 = None
path_label_5 = None

for text, key, row in btns:
    tk.Button(root, text=text, command=lambda k=key: browse_folder(k)).place(x=100, y=label_at(row))
    label = tk.Label(root, text="No path loaded", width=50, anchor="w", bg="white")
    label.place(x=250, y=label_at(row))
    globals()[f'path_label_{row}'] = label

tk.Button(root, text="Start Semantic Segmentation", command=start_semantic, bg="#008080", fg="white", width=30).place(relx=0.5, y=400, anchor="center")
tk.Button(root, text="Generate YOLO Labels", command=start_yoloseg_labels, bg="#6a0dad", fg="white", width=30).place(relx=0.5, y=440, anchor="center")
tk.Button(root, text="Start Instance Segmentation", command=start_instance_segmentation, bg="#ff5733", fg="white", width=30).place(relx=0.5, y=480, anchor="center")
tk.Button(root, text="Open Semantic Labeling Tool", command=lambda: open_labeling_tool("semantic"), bg="#007acc", fg="white", width=30).place(relx=0.5, y=520, anchor="center")
tk.Button(root, text="Open Instance Labeling Tool", command=lambda: open_labeling_tool("instance"), bg="#8b0000", fg="white", width=30).place(relx=0.5, y=560, anchor="center")

def fade_in(window, alpha=0.0):
    alpha = round(alpha + 0.05, 2)
    if alpha <= 1.0:
        window.attributes('-alpha', alpha)
        root.after(30, lambda: fade_in(window, alpha))

root.attributes('-alpha', 0.0)
fade_in(root)

root.mainloop()