\# Neuromorphic-SSD: Event-Based Object Detection (Sparse+Gated Inference)



This project implements an end-to-end \*\*event-based object detection pipeline\*\*

using \*\*Faster R-CNN\*\* on neuromorphic event frames, with a novel

\*\*Sparse+Gated inference wrapper\*\* that reduces computation on low-activity

frames.



\### Key Features

\- Custom event-camera dataset loader (H5 + timestamped bounding boxes)

\- Faster R-CNN baseline for event-frame detection

\- 2→3 channel event frame encoding (ON, OFF, ON+OFF)

\- Novel \*\*Sparse+Gated\*\* inference:

&nbsp; - Activity thresholding

&nbsp; - ROI cropping

&nbsp; - Last-frame prediction reuse

\- Tail latency benchmarking on GTX 1650 Max-Q

\- 3× throughput improvement (2.87 → 8.23 FPS)



\### Project Structure

neuromorphic-ssd/

│

├── src/

│ ├── train\_detector.py

│ ├── infer\_full.py

│ ├── infer\_sparse\_gated.py

│ ├── dataset.py

│ ├── utils/

│

├── checkpoints/ # (ignored)

├── dataset-raw/ # (ignored)

├── inference\_outputs/

├── requirements.txt

├── LICENSE

├── .gitignore

└── README.md





\### Running Inference (Sparse+Gated)

python src/infer\_sparse\_gated.py



\### Training

python src/train\_detector.py



\### License

MIT License

