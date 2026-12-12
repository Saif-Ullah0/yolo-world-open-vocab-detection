# Baseline A: Zero-Shot COCO val2017 vs Paper (Table 6)

Device: CPU-only | PyTorch: 2.14.1+cpu
Settings: `imgsz=640`, `conf=0.001`, `max_det=100`, 50 val2017 images (subset).
Note: Ultralytics `yolov8*-worldv2.pt` checkpoints were used; they differ from the official paper v1 checkpoints, and evaluation was run on a 50-image subset of COCO val2017.

| Model | Our AP | Paper AP | Our AP50 | Paper AP50 | Our AP75 | Paper AP75 |
|---|---:|---:|---:|---:|---:|---:|
| YOLO-Worldv2-S | 38.40 | 37.6 | 51.66 | 52.3 | 41.88 | 40.7 |
| YOLO-Worldv2-M | 45.82 | 42.8 | 62.15 | 58.3 | 49.31 | 46.4 |
| YOLO-Worldv2-L | 48.35 | 44.4 | 65.43 | 59.8 | 52.48 | 48.3 |
