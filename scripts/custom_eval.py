"""Evaluate YOLO-Worldv2-L zero-shot on custom non-COCO domain images."""

from __future__ import annotations

import csv
import json
import sys
import time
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

IMAGE_CONFIGS = [
    (
        "01_lahore_street_day",
        "Gemini_Generated_Image_87995fb543df4d06.jpeg",
        ["auto rickshaw", "motorbike", "helmet", "car", "van", "person"],
    ),
    (
        "02_construction_site",
        "Gemini_Generated_Image_87995fb543df4d06 (1).jpeg",
        ["excavator", "cement mixer", "wheelbarrow", "hard hat", "safety vest", "traffic cone", "shovel", "person"],
    ),
    (
        "03_market_rickshaw",
        "Gemini_Generated_Image_87995fb543df4d06 (2).jpeg",
        ["auto rickshaw", "motorbike", "helmet", "street cart", "shopping bag", "car", "person"],
    ),
    (
        "04_evening_intersection",
        "Gemini_Generated_Image_87995fb543df4d06 (3).jpeg",
        ["auto rickshaw", "scooter", "motorbike", "car", "traffic light", "street light", "person"],
    ),
]


def main() -> None:
    configure_local_caches()
    set_seed(42)

    from ultralytics import YOLOWorld

    device_info = get_device_info()
    model_name = "yolov8l-worldv2.pt"
    model = YOLOWorld(str(WEIGHTS_DIR / model_name))

    in_dir = DATA_DIR / "custom_dataset"
    out_dir = FIGURES_DIR / "custom_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig_grid, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes_flat = axes.flatten()

    csv_rows: list[dict] = []
    json_log: dict = {
        "model": model_name,
        "conf": 0.20,
        "imgsz": 640,
        "device_info": device_info,
        "images": [],
    }

    for ax, (tag, fname, prompts) in zip(axes_flat, IMAGE_CONFIGS):
        img_path = in_dir / fname
        if not img_path.exists():
            raise FileNotFoundError(f"Missing {img_path}")

        model.set_classes(prompts)
        t0 = time.perf_counter()
        res = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=0.20,
            device=device_info["device"],
            verbose=False,
        )[0]
        infer_s = time.perf_counter() - t0

        dets = []
        class_counts: dict[str, int] = {}
        if res.boxes is not None and len(res.boxes) > 0:
            for cid, conf, box in zip(
                res.boxes.cls.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                res.boxes.xyxy.cpu().tolist(),
            ):
                cls_name = prompts[int(cid)]
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                dets.append(
                    {
                        "class": cls_name,
                        "confidence": round(float(conf), 4),
                        "bbox_xyxy": [round(float(v), 1) for v in box],
                    }
                )

        annotated_bgr = res.plot()
        out_single = out_dir / f"{tag}.png"
        cv2.imwrite(str(out_single), annotated_bgr)

        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(annotated_rgb)
        ax.set_title(f"{tag}\n{len(dets)} detections | {infer_s:.2f}s", fontsize=11)
        ax.axis("off")

        counts_str = ", ".join(f"{k}:{v}" for k, v in sorted(class_counts.items()))
        csv_rows.append(
            {
                "image": tag,
                "source_file": fname,
                "prompts": ", ".join(prompts),
                "num_detections": len(dets),
                "infer_time_s": round(infer_s, 3),
                "class_counts": counts_str,
            }
        )
        json_log["images"].append(
            {
                "tag": tag,
                "source_file": fname,
                "prompts": prompts,
                "num_detections": len(dets),
                "infer_time_s": round(infer_s, 3),
                "class_counts": class_counts,
                "detections": dets,
            }
        )
        print(f"[{tag}] {len(dets)} dets ({infer_s:.2f}s) -> {counts_str}")

    fig_grid.suptitle(
        "YOLO-Worldv2-L Zero-Shot on Custom Non-COCO Domain Images (conf=0.20)",
        fontsize=14,
    )
    plt.tight_layout()
    grid_path = out_dir / "custom_dataset_grid.png"
    fig_grid.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig_grid)

    csv_path = RESULTS_DIR / "custom_dataset.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "source_file", "prompts", "num_detections", "infer_time_s", "class_counts"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    json_path = RESULTS_DIR / "custom_dataset.json"
    json_path.write_text(json.dumps(json_log, indent=2), encoding="utf-8")
    print(f"Saved {grid_path}, {csv_path}, and {json_path}")


if __name__ == "__main__":
    main()
