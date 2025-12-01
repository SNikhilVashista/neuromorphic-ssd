Neuromorphic Object Detection using Faster R-CNN with Sparse and Gated Inference

This repository contains an end-to-end pipeline for object detection on neuromorphic event camera data. The project adapts a standard Faster R-CNN (ResNet-50 FPN) detector to event-frame representations and introduces a lightweight Sparse and Gated inference mechanism designed to reduce computational overhead on modest GPUs such as the NVIDIA GTX 1650 Max-Q.

The emphasis of this work is on system performance, latency analysis, and exploiting event sparsity rather than achieving state-of-the-art accuracy.

Project Overview

Event-based cameras output asynchronous polarity events instead of conventional image frames. This provides high temporal resolution, low latency, and sparse spatial information.

This project investigates:

Whether a frame-based detector such as Faster R-CNN can be applied to event-frame representations.

How inference latency behaves on a constrained GPU.

Whether simple sparsity-aware techniques can improve throughput without modifying the detector architecture.

The work demonstrates a functioning multi-class event-frame detector and introduces a Sparse and Gated inference wrapper that conditionally runs the detector based on event activity.

Key Features

End-to-End Event Detection Pipeline:

Event .h5 recordings converted into event frames

Faster R-CNN performs detection

Visualizations and benchmarking included

Multi-Class Neuromorphic Detection:

Classes: ball, bottle, foam, mirror, nest, tape

Sparse and Gated Inference (Proposed):

Measures frame activity using ON/OFF histograms

Skips low-activity frames and reuses the last valid prediction

Crops high-activity regions and runs detector on the crop

Compute becomes proportional to event activity

Repository Structure

neuromorphic-ssd/
src/dataset.py
src/train_detector.py
src/infer_and_time.py
src/infer_sparse_gated.py
src/check_labels.py
inspect_sample.py
test_gpu.py
.gitignore
README.md

Installation

Clone the repository:
git clone https://github.com/SNikhilVashista/neuromorphic-ssd

cd neuromorphic-ssd

Install dependencies:
pip install -r requirements.txt

(Optional) Use a virtual environment:
python -m venv .venv
.venv\Scripts\activate

Dataset Preparation

Expected structure:
data/
train/
ball_001.h5
ball_001_bbox.npy
val/
test/

Each .h5 contains event frames with shape (T, 2, H, W).
Each *_bbox.npy contains timestamped bounding boxes.

Paths can be configured in dataset.py or the training scripts.

Training

Train Faster R-CNN using:
python src/train_detector.py

Checkpoints are stored in:
src/checkpoints/

Training is intended to produce a stable multi-class baseline.

Baseline Inference and Latency Measurement

Run full-frame inference:
python src/infer_and_time.py

Baseline results on GTX 1650 Max-Q (resolution 360x640):

Average latency: 348.53 ms per frame

Throughput: 2.87 FPS

This establishes the computational cost of dense detection.

Sparse and Gated Inference

Run sparsity-aware inference:
python src/infer_sparse_gated.py

Example results with ACT_THRESH = 0.02:

Skip rate: approx. 29 percent

Detector time (active frames): approx. 127 ms

Total time (all frames): approx. 121 ms

Effective throughput: approx. 8.2 FPS

This demonstrates that simple gating can improve throughput without retraining the model.

Results Summary

Detection Behavior:

Correct multi-class detections on event frames

Stable bounding boxes for large objects

System Insights:

Torchvision performs internal resizing that can introduce a hidden performance bottleneck

Explicitly setting transform.min_size and transform.max_size stabilizes runtime

Dense convolutional backbones dominate compute time

Contributions:

End-to-end multi-class detection on neuromorphic event data

Performance benchmark of Faster R-CNN on event frames using a constrained GPU

Sparse and Gated inference wrapper exploiting event sparsity

Identification and correction of internal resizing bottleneck in torchvision

Future Work

Explore lighter backbones such as ResNet-18 or MobileNet

Evaluate one-stage detectors such as SSD or YOLO

Incorporate temporal models such as ConvLSTM

Use sparse convolutional methods for event-native inference

Apply connected components or hysteresis to improve ROI gating stability

License

Add a license such as MIT, Apache 2.0, or GPL if desired.

Acknowledgements

This work was conducted as part of graduate research at Georgia State University.
Thanks to faculty advisors and the neuromorphic vision community whose tools and datasets supported this project.
