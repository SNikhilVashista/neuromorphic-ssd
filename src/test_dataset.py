import os
from torch.utils.data import DataLoader
from dataset import EventH5FrameDataset

def main():
    root = r"C:\Users\nikhi\Documents\dataset-4-raw-nikhil"
    ds = EventH5FrameDataset(root=root, split="train", resize=(360, 640))

    print("Dataset length:", len(ds))

    dl = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=lambda x: list(zip(*x)))

    imgs, targets = next(iter(dl))
    print("Batch size:", len(imgs))
    print("Image[0] shape:", imgs[0].shape)
    print("Target[0]:", targets[0])

if __name__ == "__main__":
    main()
