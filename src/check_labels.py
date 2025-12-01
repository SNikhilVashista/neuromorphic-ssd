import torch
from dataset import EventH5FrameDataset
from collections import Counter

def main():
    root = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil"

    train_ds = EventH5FrameDataset(root=root, split="train", resize=(360, 640))

    label_counts = Counter()

    for i in range(len(train_ds)):
        _, target = train_ds[i]
        labs = target["labels"].tolist()
        label_counts.update(labs)

    print("Label histogram (train):")
    for k in sorted(label_counts.keys()):
        print(f"  class_id {k}: {label_counts[k]} samples")

if __name__ == "__main__":
    main()
