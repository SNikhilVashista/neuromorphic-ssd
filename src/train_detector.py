import os
import json
import time

import torch
from torch.utils.data import DataLoader, Subset

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import box_iou

from dataset import EventH5FrameDataset


def collate_fn(batch):
    # batch: list of (img, target)
    imgs, targets = list(zip(*batch))
    return list(imgs), list(targets)


def to_3ch(img: torch.Tensor) -> torch.Tensor:
    """
    Convert [2, H, W] event tensor -> [3, H, W] for torchvision models.
    We create a 3rd channel as (on+off).
    """
    if img.shape[0] == 3:
        return img
    if img.shape[0] == 2:
        c0 = img[0:1]
        c1 = img[1:2]
        c2 = (c0 + c1)
        return torch.cat([c0, c1, c2], dim=0)
    raise ValueError(f"Unexpected channel count: {img.shape}")


def build_model(num_classes: int) -> torch.nn.Module:
    """
    num_classes includes background. If you have 5 object types, num_classes=6.
    """
    # Pretrained backbone, but head replaced
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    root = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil"

    # ----- figure out number of classes -----
    label_map_path = os.path.join(root, "label_map_dictionary.json")
    if os.path.exists(label_map_path):
        with open(label_map_path, "r") as f:
            label_map = json.load(f)
        # assume it's like {"1": "ball", "2": "bottle", ...}
        num_obj_classes = len(label_map)
    else:
        print("WARNING: label_map_dictionary.json not found, assuming 5 classes.")
        num_obj_classes = 5

    num_classes = num_obj_classes + 1  # +1 for background
    print("num_classes (including background):", num_classes)

    # ----- datasets & loaders -----
    # Full datasets
    train_ds_full = EventH5FrameDataset(root=root, split="train", resize=(360, 640))
    val_ds_full = EventH5FrameDataset(root=root, split="val", resize=(360, 640))

    # Use only every 10th sample for speed
    train_indices = list(range(0, len(train_ds_full), 10))
    val_indices = list(range(0, len(val_ds_full), 10))

    train_ds = Subset(train_ds_full, train_indices)
    val_ds = Subset(val_ds_full, val_indices)

    print(f"Using {len(train_ds)} train samples, {len(val_ds)} val samples")

    train_loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        num_workers=0,          # IMPORTANT on Windows + h5py
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=2,
        shuffle=False,
        num_workers=0,          # IMPORTANT
        collate_fn=collate_fn,
    )


    # ----- model -----
    model = build_model(num_classes)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    num_epochs = 10  # start small, you can increase later

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(num_epochs):
        print(f"\n=== EPOCH {epoch+1}/{num_epochs} ===")
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, (imgs, targets) in enumerate(train_loader):
            # convert to 3ch and move to device
            imgs = [to_3ch(img).to(device) for img in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(imgs, targets)
            losses = sum(loss for loss in loss_dict.values())
            loss_value = losses.item()
            epoch_loss += loss_value

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            if (step + 1) % 20 == 0:
                print(
                    f"  [train] step {step+1}/{len(train_loader)} "
                    f"loss={loss_value:.4f}"
                )

        lr_scheduler.step()
        t1 = time.time()
        avg_loss = epoch_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1} done. avg_loss={avg_loss:.4f} | time={t1-t0:.1f}s")

        # --- save checkpoint BEFORE validation so you don't lose work ---
        ckpt_path = os.path.join("checkpoints", f"model_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print("  Saved checkpoint:", ckpt_path)

        # ----- quick validation (robust to dict OR list output) -----
        model.eval()
        val_loss = 0.0
        num_val_batches = 0

        with torch.no_grad():
            for step, (imgs, targets) in enumerate(val_loader):
                imgs = [to_3ch(img).to(device) for img in imgs]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                out = model(imgs, targets)

                # If the model returns a dict → it's a loss dict
                if isinstance(out, dict):
                    losses = sum(loss for loss in out.values())
                    val_loss += losses.item()
                    num_val_batches += 1
                # If the model returns a list → it's detections; skip loss
                elif isinstance(out, list):
                    # optional: could compute IoU here, but we keep it simple
                    continue
                else:
                    # unexpected type; skip
                    continue

        if num_val_batches > 0:
            val_loss /= num_val_batches
            print(f"  [val] avg_loss={val_loss:.4f}")
        else:
            print("  [val] skipped loss computation (model returned detections only)")



if __name__ == "__main__":
    main()
