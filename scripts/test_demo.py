"""Test app.py locally on 3 sample images and save outputs to figures/demo/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import detect_objects
from src.utils import DATA_DIR, FIGURES_DIR, RESULTS_DIR, set_seed


def main() -> None:
    set_seed(42)
    demo_dir = FIGURES_DIR / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)

    test_cases = [
        (
            "demo_1_bus.png",
            DATA_DIR / "qualitative" / "01_bus.jpg",
            "person, bus, backpack, shoe",
        ),
        (
            "demo_2_zidane.png",
            DATA_DIR / "qualitative" / "02_zidane.jpg",
            "person, tie, suit, face",
        ),
        (
            "demo_3_indoor.png",
            DATA_DIR / "qualitative" / "03_coco_000000000139.jpg",
            "person, chair, dining table, tv, potted plant, vase",
        ),
    ]

    logs = []
    for out_name, img_path, prompts in test_cases:
        if not img_path.exists():
            raise FileNotFoundError(
                f"Expected test image at {img_path}. Run scripts/qualitative.py first."
            )
        img = Image.open(img_path).convert("RGB")
        annotated, rows, status = detect_objects(img, prompts, conf_threshold=0.25, iou_threshold=0.45)

        # Add a simple header banner with the prompt and status so the saved PNG is self-explanatory
        banner_h = 48
        canvas = Image.new("RGB", (annotated.width, annotated.height + banner_h), color=(24, 24, 27))
        canvas.paste(annotated, (0, banner_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 6), f"Prompts: {prompts}", fill=(255, 255, 255))
        draw.text((10, 26), status, fill=(180, 230, 180))

        out_path = demo_dir / out_name
        canvas.save(out_path)
        logs.append(
            {
                "output_image": str(out_path.relative_to(PROJECT_ROOT)),
                "source_image": str(img_path.relative_to(PROJECT_ROOT)),
                "prompts": prompts,
                "status": status,
                "detections": rows,
            }
        )
        print(f"Saved {out_path.name}: {status}")

    out_json = RESULTS_DIR / "demo_test.json"
    out_json.write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(f"Saved demo test log to {out_json}")


if __name__ == "__main__":
    main()
