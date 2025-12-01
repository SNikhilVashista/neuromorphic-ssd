# src/infer_sparse_gated.py
import os, json, time
import numpy as np
import cv2
import torch

from dataset import EventH5FrameDataset
from train_detector import to_3ch, build_model


def activity_mask(img2: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    # img2: [2,H,W]
    return (img2.abs().sum(dim=0) > eps)


def active_bbox(mask: torch.Tensor, margin: int, H: int, W: int):
    ys, xs = torch.where(mask)
    if ys.numel() == 0:
        return None

    y1 = int(torch.min(ys).item())
    y2 = int(torch.max(ys).item())
    x1 = int(torch.min(xs).item())
    x2 = int(torch.max(xs).item())

    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(W - 1, x2 + margin)
    y2 = min(H - 1, y2 + margin)
    return (x1, y1, x2, y2)


def draw_box(img, box, label_id, label_map=None, score=None):
    img = np.ascontiguousarray(img)
    x1, y1, x2, y2 = [int(v) for v in box]
    color = (0, 255, 0)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    if label_map:
        label = label_map.get(str(int(label_id)), str(int(label_id)))
    else:
        label = str(int(label_id))

    txt = f"{label} {score:.2f}" if score is not None else label
    cv2.putText(img, txt, (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def configure_torchvision_transform(model, min_size: int = 360, max_size: int = 640, fixed_size=None):
    """
    torchvision FasterRCNN will resize inputs using model.transform.
    Default min_size is ~800 -> slow if your inputs are 360x640.
    """
    # Option A: fixed_size (if supported)
    if fixed_size is not None and hasattr(model.transform, "fixed_size"):
        model.transform.fixed_size = fixed_size  # (H, W)
        model.transform.min_size = (min(fixed_size),)
        model.transform.max_size = max(fixed_size)
        return "fixed_size"

    # Option B: prevent upscaling
    model.transform.min_size = (min_size,)
    model.transform.max_size = max_size
    return "minmax"


def print_latency_stats(name: str, arr_ms: np.ndarray):
    """
    Print robust stats + spike counts.
    """
    arr_ms = np.asarray(arr_ms, dtype=np.float64)
    if arr_ms.size == 0:
        print(f"{name}: no samples")
        return

    p50 = np.percentile(arr_ms, 50)
    p95 = np.percentile(arr_ms, 95)
    p99 = np.percentile(arr_ms, 99)
    mean = arr_ms.mean()
    mx = arr_ms.max()

    print(f"{name}: mean={mean:.2f} ms | p50={p50:.2f} | p95={p95:.2f} | p99={p99:.2f} | max={mx:.2f}")

    # spikes (tune thresholds if you want)
    for thr in [250, 500, 1000, 2000]:
        cnt = int((arr_ms > thr).sum())
        if cnt > 0:
            print(f"  spikes > {thr} ms: {cnt}/{arr_ms.size} ({100.0*cnt/arr_ms.size:.2f}%)")


def main():
    # Variable-size crops -> benchmark False avoids occasional shape-search spikes
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---- paths ----
    root = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil"
    ckpt = r"C:\Users\nikhi\Documents\neuromorphic-ssd\src\checkpoints\model_epoch_10.pth"

    # ---- labels ----
    label_map_path = os.path.join(root, "label_map_dictionary.json")
    label_map = json.load(open(label_map_path, "r")) if os.path.exists(label_map_path) else None

    # ---- dataset ----
    ds = EventH5FrameDataset(root=root, split="val", resize=(360, 640))

    # ---- model ----
    num_classes = (len(label_map) if label_map else 6) + 1  # + background
    model = build_model(num_classes=num_classes).to(device)
    model.eval()

    # IMPORTANT: stop torchvision from upscaling to min_size=800
    mode = configure_torchvision_transform(model, min_size=360, max_size=640, fixed_size=None)
    # To force fixed size (more speed, less accuracy), try:
    # mode = configure_torchvision_transform(model, fixed_size=(320, 320))

    print("Transform mode:", mode)
    print("transform.min_size:", model.transform.min_size)
    print("transform.max_size:", model.transform.max_size)
    if hasattr(model.transform, "fixed_size"):
        print("transform.fixed_size:", model.transform.fixed_size)

    # Systems knobs: reduce proposals/detections for speed
    model.rpn.pre_nms_top_n_test = 300
    model.rpn.post_nms_top_n_test = 100
    model.roi_heads.detections_per_img = 20
    model.roi_heads.score_thresh = 0.60

    print("pre_nms_top_n_test:", model.rpn.pre_nms_top_n_test)
    print("post_nms_top_n_test:", model.rpn.post_nms_top_n_test)
    print("detections_per_img:", model.roi_heads.detections_per_img)
    print("score_thresh:", model.roi_heads.score_thresh)

    print("Loading checkpoint:", ckpt)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)

    out_dir = os.path.join(os.path.dirname(__file__), "inference_outputs_sparse")
    os.makedirs(out_dir, exist_ok=True)

    # ---- sparsity parameters ----
    ACT_THRESH = 0.02   # increase this to skip more
    MARGIN = 20
    TOPK = 10

    # ---- benchmark parameters (STOP POINT) ----
    N = 500
    indices = torch.randint(0, len(ds), (N,)).tolist()

    det_ms = []
    total_ms_ran = []
    total_ms_skipped = []

    total_ms = []
    skipped = 0
    ran = 0

    # warmup (not timed)
    img2, _ = ds[indices[0]]
    img2 = img2.to(device)
    with torch.inference_mode():
        _ = model([to_3ch(img2)])
    torch.cuda.synchronize()

    last_pred_full = None

    with torch.inference_mode():
        for t, i in enumerate(indices):
            t_total0 = time.perf_counter()

            img2, _ = ds[i]              # CPU -> from dataset
            img2 = img2.to(device)       # GPU
            H, W = img2.shape[1], img2.shape[2]

            mask = activity_mask(img2, eps=0.0)
            act = mask.float().mean().item()

            skipped_this = False

            if act < ACT_THRESH:
                skipped_this = True
                skipped += 1
                pred_full = last_pred_full
                infer_time_ms = 0.0
            else:
                roi = active_bbox(mask, margin=MARGIN, H=H, W=W)
                if roi is None:
                    skipped_this = True
                    skipped += 1
                    pred_full = last_pred_full
                    infer_time_ms = 0.0
                else:
                    ran += 1  # <-- FIX: count a real detector run
                    x1, y1, x2, y2 = roi

                    crop2 = img2[:, y1:y2 + 1, x1:x2 + 1]
                    crop3 = to_3ch(crop2)

                    torch.cuda.synchronize()
                    t_det0 = time.perf_counter()
                    pred_crop = model([crop3])[0]
                    torch.cuda.synchronize()
                    infer_time_ms = (time.perf_counter() - t_det0) * 1000.0

                    boxes = pred_crop["boxes"]
                    if boxes is not None and boxes.numel() > 0:
                        boxes[:, [0, 2]] += x1
                        boxes[:, [1, 3]] += y1

                    pred_full = {
                        "boxes": boxes,
                        "labels": pred_crop["labels"],
                        "scores": pred_crop["scores"],
                    }
                    last_pred_full = pred_full

            total_time_ms = (time.perf_counter() - t_total0) * 1000.0
            if skipped_this:
                total_ms_skipped.append(total_time_ms)
            else:
                total_ms_ran.append(total_time_ms)
            total_ms.append(total_time_ms)
            det_ms.append(infer_time_ms)

            if (t + 1) % 25 == 0:
                print(f"[{t+1}/{N}] sample {i} act={act:.4f} det={infer_time_ms:.2f} ms total={total_time_ms:.2f} ms")

            # save a few visualizations (don’t write 500 images unless you want them)
            if t < 30:
                frame = to_3ch(img2).detach().cpu().numpy()
                frame = np.transpose(frame, (1, 2, 0))
                frame = (frame - frame.min()) / (frame.max() - frame.min() + 1e-8)
                frame = (frame * 255).astype(np.uint8)
                frame = np.ascontiguousarray(frame)

                if skipped_this:
                    cv2.putText(frame, "SKIPPED (reuse last)", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

                if pred_full is not None and pred_full["boxes"] is not None and pred_full["boxes"].numel() > 0:
                    b = pred_full["boxes"].detach().cpu().numpy()
                    l = pred_full["labels"].detach().cpu().numpy()
                    s = pred_full["scores"].detach().cpu().numpy()
                    order = np.argsort(-s)[:TOPK]
                    for j in order:
                        frame = draw_box(frame, b[j], l[j], label_map, score=float(s[j]))

                cv2.imwrite(os.path.join(out_dir, f"sample_{i}.jpg"), frame)

    det_ms_np = np.array(det_ms, dtype=np.float64)
    total_ms_np = np.array(total_ms, dtype=np.float64)

    ran_det = det_ms_np[det_ms_np > 0]

    print("\n====== SPARSE+GATED SUMMARY ======")
    print(f"Threshold ACT_THRESH={ACT_THRESH}")
    print(f"Ran detector: {ran} | Skipped: {skipped} | Skip rate: {100.0*skipped/N:.1f}%")

    if ran_det.size > 0:
        print_latency_stats("DET (ran frames)", ran_det)
    else:
        print("DET (ran frames): no runs")

    print_latency_stats("TOTAL (all frames)", total_ms_np)

    print(f"Effective FPS (all frames): {1000.0/total_ms_np.mean():.2f}")
    
    print_latency_stats("TOTAL (ran frames only)", np.array(total_ms_ran))
    print_latency_stats("TOTAL (skipped frames only)", np.array(total_ms_skipped))


if __name__ == "__main__":
    main()
