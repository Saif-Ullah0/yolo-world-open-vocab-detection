# YOLO-World: Real-Time Open-Vocabulary Object Detection (Group 15)

Reproducing and extending **YOLO-World: Real-Time Open-Vocabulary Object Detection** (Cheng et al., CVPR 2024, [arXiv:2401.17270](https://arxiv.org/abs/2401.17270)).

- **Lead Author:** Saif Ullah Arshad (`BSCS23065`) — Implementation, Notebooks `01–03`, T4 GPU Benchmarks, Ablations & GitHub Repo
- **Co-Member:** Okasha — Literature Review, Baseline Comparison Tables, Charts & 14-Slide Deck Design
- **Repository:** https://github.com/Saif-Ullah0/yolo-world-open-vocab-detection

---

## Core Architecture & Innovation
Unlike closed-vocabulary detectors (YOLOv8) or slow transformer open-vocabulary detectors (Grounding DINO), YOLO-World fuses a **CSPDarknet** image backbone with a **frozen CLIP text encoder** inside a **RepVL-PAN** neck (via Text-guided CSPLayers and Image-Pooling Attention). Through **offline reparameterization**, text embeddings are folded into `1x1` convolutional weights *before* inference—removing runtime text-encoder overhead and maintaining real-time FPS regardless of vocabulary size.

> **Backend & Checkpoint Note:** On Windows Python 3.13 CPU / Colab, we use the **Ultralytics `YOLOWorld` backend** with `yolov8s-worldv2.pt`, `yolov8m-worldv2.pt`, and `yolov8l-worldv2.pt`. Ultralytics `v2` checkpoints differ from the original CVPR 2024 `v1` checkpoints.

---

## Experimental Results

### Baseline A: Zero-Shot Detection Accuracy on COCO `val2017` (80 Classes, 50-Image Subset)
Settings: `imgsz=640`, `conf=0.001`, `max_det=100`, `pycocotools` bbox AP.

| Model | Checkpoint | Our AP | Paper AP | Our AP50 | Paper AP50 | Our AP75 | Paper AP75 | AP_S | AP_M | AP_L |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO-Worldv2-S** | `yolov8s-worldv2.pt` | **38.40** | 37.6 | **51.66** | 52.3 | **41.88** | 40.7 | 21.7 | 53.9 | 62.8 |
| **YOLO-Worldv2-M** | `yolov8m-worldv2.pt` | **45.82** | 42.8 | **62.15** | 58.3 | **49.31** | 46.4 | 31.1 | 66.6 | 65.6 |
| **YOLO-Worldv2-L** | `yolov8l-worldv2.pt` | **48.35** | 44.4 | **65.43** | 59.8 | **52.48** | 48.3 | 30.2 | 65.1 | 66.2 |

### Baseline B: GPU Speed Benchmark (NVIDIA Tesla T4, FP32 PyTorch 2.14.1, CUDA 13.0, Batch = 1)
Settings: 20 warm-up images + 200 timed images with `torch.cuda.synchronize()`.

| Model | Forward Mean ± Std (ms) | Forward FPS | End-to-End Mean ± Std (ms) | End-to-End FPS |
| :--- | :---: | :---: | :---: | :---: |
| **YOLO-Worldv2-S** | 10.65 ± 2.72 | **93.86** | 12.97 ± 2.83 | **77.08** |
| **YOLO-Worldv2-M** | 17.70 ± 1.68 | **56.50** | 20.00 ± 1.82 | **50.00** |
| **YOLO-Worldv2-L** | 32.65 ± 3.00 | **30.63** | 35.30 ± 3.17 | **28.33** |

### Baseline C: Qualitative Prompt Evaluation (12 Images × 3 Settings)
Tested standard COCO classes, fine-grained parts (`head`, `wheel`, `license plate`, etc.), and referring phrases (`the person in red`, `white bus on street`, etc.).

![Smoke Test](figures/smoke_test.png)
![Qualitative Bus Comparison](figures/qualitative/01_bus_comparison.png)

### Bonus 1: YOLO-Worldv2-L vs. Grounding DINO-T (5-Image Subset, CPU)
| Model | AP | AP50 | AP75 | FPS (CPU) | Images |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO-Worldv2-L** | **53.49** | 61.24 | **59.09** | **0.40** | 5 |
| **Grounding DINO-T** | 50.52 | **63.84** | 54.78 | 0.01 | 5 |

![Bonus 1 Accuracy vs Speed](figures/bonus1_accuracy_vs_speed.png)

### Bonus 2: Prompt Wording Study (15-Image Subset, YOLO-Worldv2-L)
| Prompt Style | Example (`car`) | AP | AP50 | AP75 |
| :--- | :--- | :---: | :---: | :---: |
| `indefinite_article` | `"a car"` | **53.72** | **68.70** | **60.58** |
| `bare_noun` | `"car"` | 52.62 | 67.50 | 59.54 |
| `photo_template` | `"a photo of a car"` | 51.64 | 68.13 | 58.37 |
| `compound_vehicle_hint` | `"car, vehicle"` | 48.69 | 62.67 | 54.48 |

### Bonus 3: Vocabulary Scaling (`20 -> 1,203` LVIS Classes, 15-Image Subset, CPU)
| Vocab Size | AP | AP50 | FPS (CPU) |
| :---: | :---: | :---: | :---: |
| **20** | 10.04 | 12.01 | **0.42** |
| **80 (COCO)** | **52.62** | **67.50** | **0.42** |
| **200** | 49.94 | 63.12 | **0.41** |
| **1,203 (Full LVIS)** | 42.04 | 54.71 | **0.36** |

![Bonus 3 Vocabulary Size Scaling](figures/bonus3_vocab_size.png)

### Bonus 4: Interactive Gradio Demo (`app.py`)
![Gradio Demo Output](figures/demo/demo_1_bus.png)

---

## Project Structure & Exact Commands
- `src/utils.py` — seeding, hardware logging, local cache routing
- `scripts/smoke_test.py` — local S/M/L smoke test (`figures/smoke_test.png`, `results/smoke_test.json`)
- `scripts/qualitative.py` — 12-image qualitative evaluation (`figures/qualitative/`, `results/qualitative_summary.*`)
- `scripts/test_demo.py` & `app.py` — Gradio demo (`figures/demo/`, `results/demo_test.json`)
- `notebooks/01_baseline_A_coco_eval.ipynb` — Baseline A COCO evaluation
- `notebooks/02_baseline_B_speed_benchmark.ipynb` — Baseline B Tesla T4 speed benchmark
- `notebooks/03_bonus_experiments.ipynb` — Bonus 1–3 experiments
- `slides/index.html` — Interactive 14-slide HTML presentation deck

```powershell
# Local Setup
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run Local Experiments
.\.venv\Scripts\python.exe scripts/smoke_test.py
.\.venv\Scripts\python.exe scripts/qualitative.py --model yolov8l-worldv2.pt --conf 0.20 --imgsz 640
.\.venv\Scripts\python.exe scripts/test_demo.py
.\.venv\Scripts\python.exe app.py
```

## Deploying `app.py` to Hugging Face Spaces
1. Create a new **Gradio** Space on Hugging Face (`huggingface.co/new-space`, SDK: `Gradio`, Hardware: `CPU basic`).
2. Push `app.py`, `src/utils.py`, `src/__init__.py`, and a minimal `requirements.txt` (`ultralytics`, `gradio`, `torch`, `torchvision`, `pillow`, `opencv-python-headless`, `git+https://github.com/ultralytics/CLIP.git`).
