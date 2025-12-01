import os
import json
import time
import glob

import torch
import numpy as np
import cv2

from dataset import EventH5FrameDataset
from train_detector import to_3ch, build_model  # same folder (src/)


def latest_ckpt(ckpt_dir: str) -> str:
    ckpts = glob.glob(os.path.join(ckpt_dir, "*.pth"))
    if not ckpts:
        raise FileNotFoundError(f"No .pth checkpoints found in: {ckpt_dir}")
    ckpts.sort(key=os.path.getmtime, reverse=True)
    return ckpts[0]


def get_label_map(root: str):
    # expects {"1":"ball", ...} (json keys will be strings)
    path = os.path.join(root, "label_map_dictionary.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            m = json.load(f)
        return m
    return None


def draw_box(img, box, label_id, label_map=None, score=None):
    img = np.ascontiguousarray(img)

    x1, y1, x2, y2 = [int(v) for v in box]
    color = (0, 255, 0)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    if label_map:
        # json keys are strings
        label = label_map.get(str(int(label_id)), str(int(label_id)))
    else:
        label = str(int(label_id))

    text = f"{label} {score:.2f}" if score is not None else label
    cv2.putText(img, text, (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def main():
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    root = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil"

    # Dataset
    ds = EventH5FrameDataset(root=root, split="val", resize=(360, 640))
    label_map = get_label_map(root)

    # Model
    num_obj_classes = len(label_map) if label_map else 6
    num_classes = num_obj_classes + 1  # + background
    model = build_model(num_classes=num_classes).to(device)
    model.eval()

    # Optional speed knobs (help a lot for latency)
    model.rpn.pre_nms_top_n_test = 600
    model.rpn.post_nms_top_n_test = 200
    model.roi_heads.detections_per_img = 50
    model.roi_heads.score_thresh = 0.50

    # Checkpoint (auto latest)
    this_dir = os.path.dirname(__file__)             # ...\neuromorphic-ssd\src
    ckpt_dir = os.path.join(this_dir, "checkpoints") # ...\src\checkpoints
    ckpt_path = latest_ckpt(ckpt_dir)
    print("Loading checkpoint:", ckpt_path)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    os.makedirs(os.path.join(this_dir, "inference_outputs"), exist_ok=True)

    # Choose 10 random samples
    indices = torch.randint(0, len(ds), (10,)).tolist()

    # Warmup (don’t time)
    img0, _ = ds[indices[0]]
    img0 = to_3ch(img0).to(device)
    with torch.inference_mode():
        _ = model([img0])
    torch.cuda.synchronize()

    total_ms = 0.0
    count = 0

    with torch.inference_mode():
        for idx in indices:
            img, _ = ds[idx]
            img3 = to_3ch(img).to(device)  # [3,H,W]

            # TIME ONLY FORWARD
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model([img3])[0]
            torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            total_ms += infer_ms
            count += 1
            print(f"[sample {idx}] inference time = {infer_ms:.2f} ms")

            # --- visualization ---
            frame = img3.detach().cpu().numpy()  # [3,H,W]
            frame = np.transpose(frame, (1, 2, 0))
            frame = (frame - frame.min()) / (frame.max() - frame.min() + 1e-8)
            frame = (frame * 255).astype(np.uint8)
            frame = np.ascontiguousarray(frame)

            boxes = out["boxes"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()

            # draw topK
            topk = 10
            order = np.argsort(-scores)[:topk]
            for j in order:
                frame = draw_box(frame, boxes[j], labels[j], label_map, score=float(scores[j]))

            out_path = os.path.join(this_dir, "inference_outputs", f"sample_{idx}.jpg")
            cv2.imwrite(out_path, frame)
            print("Saved:", out_path)

    avg_ms = total_ms / max(1, count)
    fps = 1000.0 / avg_ms
    print("\n====== INFERENCE SUMMARY ======")
    print(f"Avg latency: {avg_ms:.2f} ms per frame")
    print(f"FPS: {fps:.2f}")


if __name__ == "__main__":
    main()
