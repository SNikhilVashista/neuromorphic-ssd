import h5py
import numpy as np

h5_path = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil\train\ball_moving.h5"
bbox_path = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil\train\ball_moving_bbox.npy"
label_path = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil\train\ball_moving_labels.txt"

print("\n===== H5 CONTENTS =====")
with h5py.File(h5_path, "r") as f:
    print("Keys:", list(f.keys()))
    for key in f.keys():
        arr = f[key][:]
        print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")
        print("sample values:", arr[:10])

print("\n===== BBOX NP ARRAY =====")
bbox = np.load(bbox_path)
print("bbox shape:", bbox.shape)
print("bbox sample:", bbox[:5])

print("\n===== LABELS TXT =====")
with open(label_path, "r") as f:
    for i in range(5):
        print(next(f).strip())
