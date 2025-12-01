import os
import glob
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F


class EventH5FrameDataset(Dataset):
    """
    Dataset for neuromorphic event frames stored as:

    root/
      train|val|test/
        ball_moving.h5
        ball_moving_bbox.npy
        ...
        bottle_moving.h5
        bottle_moving_bbox.npy
        ...

    Each .h5: data[t, 2, H, W]  (2 event channels)
    Each .npy: per-row:
        [timestamp, x, y, w, h, track_id, event_code, class_id]

    BUT we ignore class_id in the file and derive the class from the filename:

        1: ball
        2: bottle
        3: foam
        4: mirror
        5: nest
        6: tape
    """

    CLASS_TO_ID = {
        "ball": 1,
        "bottle": 2,
        "foam": 3,
        "mirror": 4,
        "nest": 5,
        "tape": 6,
    }

    def __init__(self, root, split="train", resize=(360, 640)):
        super().__init__()
        self.root = root
        self.split = split
        self.resize = resize

        split_dir = os.path.join(root, split)
        h5_files = sorted(glob.glob(os.path.join(split_dir, "*.h5")))
        if not h5_files:
            raise RuntimeError(f"No .h5 files found in {split_dir}")

        self.samples = []

        for h5_path in h5_files:
            base = os.path.basename(h5_path)          # e.g. "ball_moving.h5"
            prefix = base.split("_")[0].lower()       # "ball"
            class_id = self.CLASS_TO_ID.get(prefix, 1)

            bbox_path = h5_path.replace(".h5", "_bbox.npy")
            if not os.path.exists(bbox_path):
                raise RuntimeError(f"Missing bbox file for {h5_path}: {bbox_path}")

            # ---- LOAD BBOX ARRAY ROBUSTLY ----
            raw = np.load(bbox_path, allow_pickle=True)

            # Case 1: structured array with named fields (your case)
            if raw.dtype.names is not None:
                # Expected fields: 't', 'x', 'y', 'w', 'h', 'class_id', ...
                if not all(name in raw.dtype.names for name in ("t", "x", "y", "w", "h")):
                    raise RuntimeError(
                        f"Structured bbox dtype {raw.dtype} does not have expected fields "
                        f"('t','x','y','w','h') in {bbox_path}"
                    )

                ts = raw["t"].astype(np.float32)
                xs = raw["x"].astype(np.float32)
                ys = raw["y"].astype(np.float32)
                ws = raw["w"].astype(np.float32)
                hs = raw["h"].astype(np.float32)

            else:
                # Case 2: plain numeric array, shape (N, >=5)
                if raw.ndim == 1:
                    rows = np.stack(raw).astype(np.float32)
                else:
                    rows = raw.astype(np.float32)

                if rows.shape[1] < 5:
                    raise RuntimeError(
                        f"Unexpected bbox shape {rows.shape} in {bbox_path}, "
                        "expected at least 5 columns (ts, x, y, w, h, ...)"
                    )

                ts = rows[:, 0]
                xs = rows[:, 1]
                ys = rows[:, 2]
                ws = rows[:, 3]
                hs = rows[:, 4]

            # Open once to get T, H, W
            with h5py.File(h5_path, "r") as f:
                data = f["data"]
                T, C, H, W = data.shape

            # time to frame index mapping
            if len(ts) > 1:
                dt = np.median(np.diff(ts))
                if dt == 0:
                    dt = 1.0
            else:
                dt = 1.0
            t0 = ts.min()

            frame_indices = np.round((ts - t0) / dt).astype(int)
            frame_indices = np.clip(frame_indices, 0, T - 1)

            # Group boxes per frame
            frame_to_boxes = {}
            for fi, x, y, w, h in zip(frame_indices, xs, ys, ws, hs):
                frame_to_boxes.setdefault(fi, []).append((x, y, w, h))

            # Create one sample per frame
            for fi in range(T):
                boxes = frame_to_boxes.get(fi, [])
                boxes = (
                    np.array(boxes, dtype=np.float32)
                    if boxes
                    else np.zeros((0, 4), dtype=np.float32)
                )
                self.samples.append(
                    {
                        "h5_path": h5_path,
                        "frame_idx": fi,
                        "boxes": boxes,
                        "class_id": class_id,
                        "H": H,
                        "W": W,
                    }
                )

        print(
            f"[EventH5FrameDataset] split={split} | num_files={len(h5_files)} "
            f"| num_samples={len(self.samples)}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        info = self.samples[idx]
        h5_path = info["h5_path"]
        frame_idx = info["frame_idx"]
        boxes_xywh = info["boxes"].copy()
        class_id = info["class_id"]
        H = info["H"]
        W = info["W"]

        # Load frame [2, H, W] from HDF5
        with h5py.File(h5_path, "r") as f:
            frame = f["data"][frame_idx]  # shape: (2, H, W)

        img = torch.from_numpy(frame).float()  # [2, H, W]

        # Resize if requested
        if self.resize is not None:
            new_h, new_w = self.resize
            img = F.interpolate(
                img.unsqueeze(0),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            if boxes_xywh.size > 0:
                scale_y = new_h / H
                scale_x = new_w / W
                boxes_xywh[:, 0] *= scale_x
                boxes_xywh[:, 2] *= scale_x
                boxes_xywh[:, 1] *= scale_y
                boxes_xywh[:, 3] *= scale_y
            H, W = new_h, new_w

        # Convert xywh -> xyxy
        if boxes_xywh.size > 0:
            x = boxes_xywh[:, 0]
            y = boxes_xywh[:, 1]
            w = boxes_xywh[:, 2]
            h = boxes_xywh[:, 3]

            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h

            boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
            boxes = torch.from_numpy(boxes_xyxy).float()
            labels = torch.full((boxes.shape[0],), class_id, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }

        return img, target
