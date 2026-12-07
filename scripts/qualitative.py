"""Baseline C: Qualitative evaluation on 12 images across three prompt settings."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    WEIGHTS_DIR,
    configure_local_caches,
    get_device_info,
    set_seed,
)

# 12 diverse images (2 bundled in external/YOLO-World + 10 public COCO val2017 images)
IMAGE_SPECS = [
    ("01_bus", None, PROJECT_ROOT / "external" / "YOLO-World" / "demo" / "sample_images" / "bus.jpg"),
    ("02_zidane", None, PROJECT_ROOT / "external" / "YOLO-World" / "demo" / "sample_images" / "zidane.jpg"),
    ("03_coco_000000000139", "http://images.cocodataset.org/val2017/000000000139.jpg", None),
    ("04_coco_000000000285", "http://images.cocodataset.org/val2017/000000000285.jpg", None),
    ("05_coco_000000000632", "http://images.cocodataset.org/val2017/000000000632.jpg", None),
    ("06_coco_000000000724", "http://images.cocodataset.org/val2017/000000000724.jpg", None),
    ("07_coco_000000000776", "http://images.cocodataset.org/val2017/000000000776.jpg", None),
    ("08_coco_000000000785", "http://images.cocodataset.org/val2017/000000000785.jpg", None),
    ("09_coco_000000000802", "http://images.cocodataset.org/val2017/000000000802.jpg", None),
    ("10_coco_000000000872", "http://images.cocodataset.org/val2017/000000000872.jpg", None),
    ("11_coco_000000000885", "http://images.cocodataset.org/val2017/000000000885.jpg", None),
    ("12_coco_000000001000", "http://images.cocodataset.org/val2017/000000001000.jpg", None),
]

PROMPT_SETTINGS = {
    "standard": [
        "person", "bicycle", "car", "motorcycle", "bus", "traffic light",
        "stop sign", "dog", "bear", "chair", "couch", "potted plant",
        "bed", "dining table", "tv", "laptop", "tie", "tennis racket",
        "skis", "refrigerator", "book", "vase",
    ],
    "fine_grained": [
        "head", "face", "arm", "hand", "leg", "wheel", "windshield",
        "headlight", "license plate", "shoe", "collar", "pillow",
        "lamp", "keyboard", "glasses", "handle",
    ],
    "referring": [
        "the person in red",
        "person wearing a tie",
        "person playing tennis",
        "person on skis",
        "white bus on street",
        "brown bear",
        "wooden dining table",
        "parked car",
    ],
}


def prepare_images() -> list[tuple[str, Path]]:
    """Ensure all 12 qualitative images exist locally under data/qualitative/."""
    qual_dir = DATA_DIR / "qualitative"
    qual_dir.mkdir(parents=True, exist_ok=True)
    resolved: list[tuple[str, Path]] = []

    for name, url, local_src in IMAGE_SPECS:
        dest = qual_dir / f"{name}.jpg"
        if not dest.exists():
            if local_src is not None and local_src.exists():
                dest.write_bytes(local_src.read_bytes())
            elif url is not None:
                urllib.request.urlretrieve(url, dest)
            else:
                raise FileNotFoundError(f"Missing image source for {name}")
        resolved.append((name, dest))
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline C: Qualitative YOLO-World evaluation")
    parser.add_argument("--model", default="yolov8l-worldv2.pt", help="Checkpoint filename in weights/")
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    args = parser.parse_args()

    configure_local_caches()
    set_seed(42)

    from ultralytics import YOLOWorld

    device_info = get_device_info()
    ckpt_path = WEIGHTS_DIR / args.model
    model = YOLOWorld(str(ckpt_path))

    images = prepare_images()
    out_dir = FIGURES_DIR / "qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    detailed_log: dict = {
        "model": args.model,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "device_info": device_info,
        "prompt_settings": PROMPT_SETTINGS,
        "images": [],
    }

    for img_name, img_path in images:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        img_record: dict = {"image": img_name, "path": str(img_path.relative_to(PROJECT_ROOT)), "settings": {}}

        for ax, (setting_name, vocab) in zip(axes, PROMPT_SETTINGS.items()):
            model.set_classes(vocab)
            t0 = time.perf_counter()
            preds = model.predict(
                source=str(img_path),
                imgsz=args.imgsz,
                conf=args.conf,
                device=device_info["device"],
                verbose=False,
            )
            infer_s = time.perf_counter() - t0
            res = preds[0]

            detections = []
            if res.boxes is not None and len(res.boxes) > 0:
                for cid, conf, box in zip(
                    res.boxes.cls.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                    res.boxes.xyxy.cpu().tolist(),
                ):
                    detections.append(
                        {
                            "class": vocab[int(cid)],
                            "confidence": round(float(conf), 4),
                            "bbox_xyxy": [round(float(v), 1) for v in box],
                        }
                    )

            annotated_rgb = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
            ax.imshow(annotated_rgb)
            ax.set_title(f"{setting_name} ({len(detections)} dets, {infer_s:.2f}s)", fontsize=10)
            ax.axis("off")

            top_labels = ", ".join(f"{d['class']}({d['confidence']:.2f})" for d in detections[:5])
            summary_rows.append(
                {
                    "image": img_name,
                    "setting": setting_name,
                    "num_detections": len(detections),
                    "infer_time_s": round(infer_s, 3),
                    "top_detections": top_labels,
                }
            )
            img_record["settings"][setting_name] = {
                "num_detections": len(detections),
                "infer_time_s": round(infer_s, 3),
                "detections": detections,
            }

        fig.suptitle(f"{img_name} | Model: {args.model} | conf={args.conf}", fontsize=12)
        plt.tight_layout()
        fig_path = out_dir / f"{img_name}_comparison.png"
        fig.savefig(fig_path, dpi=140, bbox_inches="tight")
        plt.close(fig)

        detailed_log["images"].append(img_record)
        print(f"Processed {img_name} -> {fig_path.name}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "qualitative_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "setting", "num_detections", "infer_time_s", "top_detections"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = RESULTS_DIR / "qualitative_summary.json"
    json_path.write_text(json.dumps(detailed_log, indent=2), encoding="utf-8")
    print(f"Saved qualitative results to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
