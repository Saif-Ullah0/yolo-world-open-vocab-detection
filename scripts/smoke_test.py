"""Agent 1 smoke test: load YOLO-World S/M/L via Ultralytics, run inference, and log outputs."""

from __future__ import annotations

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

CHECKPOINTS = [
    ("YOLO-Worldv2-S", "yolov8s-worldv2.pt"),
    ("YOLO-Worldv2-M", "yolov8m-worldv2.pt"),
    ("YOLO-Worldv2-L", "yolov8l-worldv2.pt"),
]
VOCAB = ["person", "dog", "bicycle"]
SAMPLE_IMAGE_URL = "https://ultralytics.com/images/bus.jpg"


def get_sample_image() -> Path:
    """Return a local sample image path, downloading one if needed."""
    repo_sample = PROJECT_ROOT / "external" / "YOLO-World" / "demo" / "sample_images" / "bus.jpg"
    if repo_sample.exists():
        return repo_sample

    local_sample = DATA_DIR / "sample_bus.jpg"
    if not local_sample.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SAMPLE_IMAGE_URL, local_sample)
    return local_sample


def main() -> None:
    configure_local_caches()
    set_seed(42)

    from ultralytics import YOLOWorld
    import ultralytics

    device_info = get_device_info()
    sample_path = get_sample_image()

    fig, axes = plt.subplots(1, len(CHECKPOINTS), figsize=(18, 6))
    if len(CHECKPOINTS) == 1:
        axes = [axes]

    results_log: dict = {
        "backend": f"ultralytics=={ultralytics.__version__} (YOLOWorld)",
        "official_repo_note": (
            "Official AILab-CVC/YOLO-World requires mmcv/mmdet/mmyolo (Python <=3.11); "
            "using Ultralytics YOLOWorld v2 checkpoints on Windows Python 3.13 CPU."
        ),
        "device_info": device_info,
        "vocabulary": VOCAB,
        "sample_image": str(sample_path.relative_to(PROJECT_ROOT)),
        "models": [],
    }

    for ax, (label, ckpt_name) in zip(axes, CHECKPOINTS):
        ckpt_path = WEIGHTS_DIR / ckpt_name
        t0 = time.perf_counter()
        model = YOLOWorld(str(ckpt_path))
        model.set_classes(VOCAB)
        load_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = model.predict(
            source=str(sample_path),
            imgsz=640,
            conf=0.25,
            device=device_info["device"],
            verbose=False,
        )
        infer_time_s = time.perf_counter() - t1

        res = preds[0]
        detections = []
        if res.boxes is not None and len(res.boxes) > 0:
            cls_ids = res.boxes.cls.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            xyxy = res.boxes.xyxy.cpu().tolist()
            for cid, conf, box in zip(cls_ids, confs, xyxy):
                detections.append(
                    {
                        "class": VOCAB[int(cid)],
                        "confidence": round(float(conf), 4),
                        "bbox_xyxy": [round(float(v), 2) for v in box],
                    }
                )

        annotated_bgr = res.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(annotated_rgb)
        ax.set_title(
            f"{label}\n{len(detections)} detections | {infer_time_s:.2f}s",
            fontsize=11,
        )
        ax.axis("off")

        results_log["models"].append(
            {
                "name": label,
                "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)),
                "load_time_s": round(load_time_s, 3),
                "inference_time_s": round(infer_time_s, 3),
                "num_detections": len(detections),
                "detections": detections,
            }
        )
        print(
            f"[{label}] ckpt={ckpt_name} | detections={len(detections)} "
            f"| load={load_time_s:.2f}s | infer={infer_time_s:.2f}s"
        )

    fig.suptitle(
        f"YOLO-World Smoke Test | Vocab: {VOCAB} | Device: {device_info['device_name']}",
        fontsize=13,
    )
    plt.tight_layout()

    out_fig = FIGURES_DIR / "smoke_test.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    out_json = RESULTS_DIR / "smoke_test.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results_log, indent=2), encoding="utf-8")

    print(f"Saved figure to {out_fig}")
    print(f"Saved log to {out_json}")


if __name__ == "__main__":
    main()
