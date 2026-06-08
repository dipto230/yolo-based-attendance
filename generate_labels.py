import os
import face_recognition
import numpy as np
from PIL import Image

# Input and output folders
input_dir = "data/known_faces"
output_label_dir = "data/labels_raw"
fixed_dir = "data/fixed_faces"

os.makedirs(output_label_dir, exist_ok=True)
os.makedirs(fixed_dir, exist_ok=True)

# Collect all class names
class_names = sorted([d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))])
class_map = {name: idx for idx, name in enumerate(class_names)}

# Save class list for YOLO
with open(os.path.join(output_label_dir, "classes.txt"), "w") as f:
    f.write("\n".join(class_names))

for person in class_names:
    person_folder = os.path.join(input_dir, person)
    class_id = class_map[person]

    for img_file in os.listdir(person_folder):
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_path = os.path.join(person_folder, img_file)

        try:
            # Force image into 8-bit RGB
            pil_image = Image.open(img_path).convert("RGB")

            # Re-save as clean RGB JPEG
            fixed_path = os.path.join(fixed_dir, img_file)
            pil_image.save(fixed_path, format="JPEG", quality=95)

            # Reload as numpy
            image = np.array(pil_image, dtype=np.uint8)

            # Detect faces
            face_locations = face_recognition.face_locations(image)

            height, width, _ = image.shape
            labels = []
            for top, right, bottom, left in face_locations:
                x_center = ((left + right) / 2) / width
                y_center = ((top + bottom) / 2) / height
                w = (right - left) / width
                h = (bottom - top) / height
                labels.append(f"{class_id} {x_center} {y_center} {w} {h}")

            if labels:
                label_file = os.path.join(output_label_dir, img_file.rsplit('.', 1)[0] + ".txt")
                with open(label_file, "w") as f:
                    f.write("\n".join(labels))

            print(f"[OK] {img_file} -> {len(labels)} face(s)")

        except Exception as e:
            print(f"[FAIL] {img_file} due to error: {e}")
