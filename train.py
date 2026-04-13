import cv2
import numpy as np
from PIL import Image
import os

def train_model():
    """
    Trains the face recognizer model using images from the 'dataset' directory.
    Saves the trained model as 'trainer.yml' and the labels as 'labels.txt'.
    """
    path = "dataset"
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    face_samples = []
    ids = []
    label_map = {}
    current_id = 0

    print("[INFO] Training faces. It will take a few seconds. Wait ...")

    for root, dirs, files in os.walk(path):
        for dir_name in dirs:
            if dir_name not in label_map.values():
                label_map[current_id] = dir_name
                user_id = current_id
                current_id += 1

                user_path = os.path.join(root, dir_name)
                for file_name in os.listdir(user_path):
                    if file_name.endswith(('.jpg', '.png')):
                        img_path = os.path.join(user_path, file_name)
                        pil_img = Image.open(img_path).convert('L')
                        img_numpy = np.array(pil_img, 'uint8')
                        face_samples.append(img_numpy)
                        ids.append(user_id)

    if len(face_samples) < 2:
        raise ValueError("Not enough training images. Add at least 2 face samples before training.")

    recognizer.train(face_samples, np.array(ids))
    recognizer.write("trainer.yml")

    with open("labels.txt", "w") as f:
        for id_, name in label_map.items():
            f.write(f"{id_},{name}\n")

    print(f"[INFO] {len(np.unique(ids))} faces trained. Exiting Program")

if __name__ == "__main__":
    train_model()