# Neuromorphic Object Detection with Faster R-CNN and Sparse-Gated Inference

This repository implements an end-to-end object detection pipeline for neuromorphic event camera data using Torchvision’s Faster R-CNN (ResNet-50 FPN). It introduces a Sparse-Gated Inference method designed to improve throughput on modest GPUs such as the NVIDIA GTX 1650 Max-Q.

The primary focus is on benchmarking performance metrics such as average latency, tail latency (p95), and effective throughput, rather than maximizing accuracy.

---

## 1. Overview

Neuromorphic event cameras output asynchronous ON/OFF events rather than conventional RGB frames. This allows:

- High temporal resolution  
- Low latency  
- High dynamic range  
- Sparse spatial activation (only pixel changes are transmitted)

This project investigates:

1. Whether frame-based detectors such as Faster R-CNN can operate effectively on stacked event frames.
2. Whether event sparsity can be exploited to reduce inference costs.

The implementation consists of a baseline detector and a Sparse-Gated inference wrapper that dynamically avoids unnecessary computation based on input activity levels.

---

## 2. Repository Structure

```text
neuromorphic-ssd/
├── src/
│   ├── dataset.py              # Data loading utilities
│   ├── train_detector.py       # Training script
│   ├── infer_and_time.py       # Full-frame inference with timing
│   ├── infer_sparse_gated.py   # Sparse-Gated inference wrapper
│   ├── check_labels.py         # Label consistency checks
├── inspect_sample.py           # Visualization and inspection
├── test_gpu.py                 # GPU capability testing
├── .gitignore
└── README.md
```

---

## 3. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/SNikhilVashista/neuromorphic-ssd.git
cd neuromorphic-ssd
```

### Step 2: Create and Activate Virtual Environment (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Dataset Format

Expected directory layout:

```text
dataset-root/
├── train/
│   ├── ball_001.h5
│   ├── ball_001_bbox.npy
│   └── ...
├── val/
└── test/
```

### File Descriptions

- `.h5`: Event tensors of shape `(T, 2, H, W)`  
- `_bbox.npy`: Bounding boxes containing fields `(t, x, y, w, h, ...)`

### Supported Object Classes

- ball
- bottle
- foam
- mirror
- nest
- tape

> Note: Ensure consistent coordinate formats and timestamp definitions across dataset.

---

## 5. Training Procedure

To train the Faster R-CNN model on event frames, execute:

```bash
python src/train_detector.py
```

Checkpoints are automatically saved to:

```text
src/checkpoints/
```

---

## 6. Baseline Inference and Latency

To evaluate full-frame inference performance:

```bash
python src/infer_and_time.py
```

### Example Results (GTX 1650 Max-Q, Input: 360×640)

- Average latency per frame: 348.53 ms  
- Effective throughput: 2.87 frames per second (FPS)

---

## 7. Sparse-Gated Inference

To enable sparsity-aware inference:

```bash
python src/infer_sparse_gated.py
```

### Methodology

1. Compute input activity score.
2. If activity < threshold, skip model inference and reuse previous result.
3. If activity ≥ threshold:
   - Extract a region-of-interest (ROI) crop around active pixels.
   - Perform inference only on the cropped region.
   - Remap predicted bounding boxes to full-frame coordinates.

---

## 8. Sparse-Gated Benchmark Results

Evaluation on 500 validation frames (360×640 resolution) with `ACT_THRESH = 0.02`:

- Skip rate: 29.4%
- Effective FPS: 8.23
- Total inference time across all frames:
  - Mean: 121.43 ms  
  - 95th percentile (p95): 174.67 ms
- Detector time (for frames that triggered inference):
  - Mean: 127.49 ms  
  - p95: 139.13 ms

### Performance Comparison

| Method               | Avg Total (ms) | p95 Total (ms) | Effective FPS |
|----------------------|----------------|----------------|----------------|
| Full-frame baseline  | 348.53         | –              | 2.87           |
| Sparse-Gated         | 121.43         | 174.67         | 8.23           |

---

## 9. Key Contributions

- Integrated support for two-channel neuromorphic event frames in Faster R-CNN
- Sparse-Gated inference framework leveraging activity-based skipping and dynamic ROI cropping
- System-level benchmarking on consumer-grade GPUs
- Explicit transform control to avoid unintentional resolution scaling
- Substantial speedup without altering the model architecture

---

## 10. Limitations

- ResNet-50 FPN backbone is computationally intensive for real-time neuromorphic processing
- ROI cropping becomes less efficient under globally active scenes
- Frame skipping may cause delayed detection for objects that suddenly appear
- Dataset is small and lacks cross-scene variability

---

## 11. Future Directions

- Replace backbone with lightweight networks (e.g., ResNet-18, MobileNet)
- Explore one-stage detectors (e.g., SSD, YOLO) adapted to event frames
- Improve ROI extraction using morphological operators or connected components
- Investigate sparse convolutional models and event-native architectures
- Incorporate short-term temporal aggregation or recurrent heads

---

## Appendix: Benchmarking Best Practices

To ensure valid GPU-based performance metrics:

- Use `model.eval()` and `torch.no_grad()` during inference
- Pre-warm the model with 50–100 dummy frames
- Surround all timed code with `torch.cuda.synchronize()` to account for asynchronous execution
- Report multiple statistics: average, median (p50), p95, and p99 latency
- Distinguish between:
  - End-to-end latency (including preprocessing and postprocessing)
  - Model-only latency (pure inference)

---

## Example Commands

### Training
```bash
python src/train_detector.py
```

### Baseline Inference
```bash
python src/infer_and_time.py
```

### Sparse-Gated Inference
```bash
python src/infer_sparse_gated.py
```
