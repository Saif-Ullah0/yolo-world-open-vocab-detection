"""Bonus 4: Interactive Gradio demo for open-vocabulary YOLO-World detection."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import gradio as gr
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import WEIGHTS_DIR, configure_local_caches, get_device_info, set_seed

configure_local_caches()
set_seed(42)

MODEL_NAME = "yolov8s-worldv2.pt"
_MODEL = None
_DEVICE_INFO = get_device_info()


def get_model():
    """Lazily load the smallest YOLO-Worldv2 model so CPU inference stays responsive."""
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLOWorld

        _MODEL = YOLOWorld(str(WEIGHTS_DIR / MODEL_NAME))
    return _MODEL


def detect_objects(
    image: Image.Image | None,
    prompt_text: str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> tuple[Image.Image | None, list[list], str]:
    """Run open-vocabulary detection on an uploaded image with comma-separated prompts."""
    if image is None:
        return None, [], "Please upload an image."

    classes = [c.strip() for c in prompt_text.split(",") if c.strip()]
    if not classes:
        return image, [], "Please enter at least one comma-separated class name."

    model = get_model()
    model.set_classes(classes)

    t0 = time.perf_counter()
    results = model.predict(
        source=image,
        imgsz=640,
        conf=float(conf_threshold),
        iou=float(iou_threshold),
        device=_DEVICE_INFO["device"],
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    res = results[0]
    annotated_bgr = res.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    out_image = Image.fromarray(annotated_rgb)

    rows: list[list] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for cid, conf, box in zip(
            res.boxes.cls.cpu().tolist(),
            res.boxes.conf.cpu().tolist(),
            res.boxes.xyxy.cpu().tolist(),
        ):
            rows.append(
                [
                    classes[int(cid)],
                    round(float(conf), 4),
                    [round(float(v), 1) for v in box],
                ]
            )

    status = (
        f"Model: {MODEL_NAME} | Device: {_DEVICE_INFO['device_name']} | "
        f"Detections: {len(rows)} | Inference: {elapsed_ms:.1f} ms"
    )
    return out_image, rows, status


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks UI."""
    with gr.Blocks(title="YOLO-World Open-Vocabulary Object Detection") as demo:
        gr.Markdown(
            "# YOLO-World Open-Vocabulary Object Detection\n"
            "Upload an image and enter comma-separated object prompts (zero-shot, no retraining)."
        )
        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="pil", label="Input Image")
                prompt_box = gr.Textbox(
                    label="Object Prompts (comma-separated)",
                    value="person, dog, bicycle, car, bus",
                    placeholder="e.g. person, backpack, helmet, rickshaw",
                )
                conf_slider = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence Threshold")
                iou_slider = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="NMS IoU Threshold")
                run_btn = gr.Button("Detect Objects", variant="primary")

            with gr.Column(scale=1):
                output_img = gr.Image(type="pil", label="Detections")
                status_text = gr.Textbox(label="Run Summary", interactive=False)
                detections_table = gr.Dataframe(
                    headers=["Class", "Confidence", "Box [x1, y1, x2, y2]"],
                    label="Detected Boxes",
                    interactive=False,
                )

        run_btn.click(
            fn=detect_objects,
            inputs=[input_img, prompt_box, conf_slider, iou_slider],
            outputs=[output_img, detections_table, status_text],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(share=False)
