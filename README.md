# YOLO-World: Open-Vocabulary Object Detection (ANN-DL Fall 2026, Group 15)

Reproducing and extending **YOLO-World: Real-Time Open-Vocabulary Object Detection** (CVPR 2024, arXiv:2401.17270).

## Backend & Checkpoint Note
- The official `AILab-CVC/YOLO-World` repository targets Python 3.7–3.11 with `mmcv==2.0.0`, `mmdet==3.0.0`, and `mmyolo==0.6.0`.
- On this Windows Python 3.13 CPU environment, we use the **Ultralytics `YOLOWorld` backend** with `yolov8s-worldv2.pt`, `yolov8m-worldv2.pt`, and `yolov8l-worldv2.pt` (downloaded into `weights/`). As required, the report explicitly notes that Ultralytics v2 checkpoints may differ from the paper's original v1 checkpoints.

## Project Structure
- `src/` — shared seeding, device info, and local cache configuration (`src/utils.py`)
- `scripts/` — local Python scripts (`smoke_test.py`, `qualitative.py`, `test_demo.py`)
- `notebooks/` — self-contained Google Colab GPU notebooks for heavy experiments (`01_baseline_A_coco_eval.ipynb`, `02_baseline_B_speed_benchmark.ipynb`, `03_bonus_experiments.ipynb`)
- `results/` — logged CSV/JSON outputs and markdown analyses
- `figures/` — saved plots, qualitative comparisons, and Gradio demo screenshots
- `weights/` — downloaded YOLO-World checkpoints
- `data/` — local sample images and qualitative image set
- `report/` — final report and slides
- `app.py` — Gradio interactive demo (Bonus 4)

## Local Setup (Windows PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Exact Commands for Every Experiment

### 1. Agent 1: Smoke Test (Local CPU)
```powershell
.\.venv\Scripts\python.exe scripts/smoke_test.py
```
Outputs: `figures/smoke_test.png`, `results/smoke_test.json`.

### 2. Baseline C: Qualitative Evaluation on 12 Images (Local CPU)
```powershell
.\.venv\Scripts\python.exe scripts/qualitative.py --model yolov8l-worldv2.pt --conf 0.20 --imgsz 640
```
Outputs: `figures/qualitative/*_comparison.png`, `results/qualitative_summary.csv`, `results/qualitative_summary.json`.

### 3. Bonus 4: Gradio Demo App (Local CPU)
Run automated 3-image verification:
```powershell
.\.venv\Scripts\python.exe scripts/test_demo.py
```
Launch interactive UI:
```powershell
.\.venv\Scripts\python.exe app.py
```
Outputs: `figures/demo/demo_*.png`, `results/demo_test.json`.

### 4. Heavy GPU Experiments (Google Colab T4/L4/A100)
Upload each notebook from `notebooks/` to Google Colab with a GPU runtime enabled, run all cells, and copy the generated files into `results/` and `figures/`:
- **Baseline A (COCO val2017, 5,000 images):** `notebooks/01_baseline_A_coco_eval.ipynb` -> `results/coco_zero_shot.csv`, `results/baseline_vs_paper.md`
- **Baseline B (Speed Benchmark):** `notebooks/02_baseline_B_speed_benchmark.ipynb` -> `results/speed.csv`
- **Bonus 1–3 (Grounding DINO-T, Prompt Wording, Vocab Size):** `notebooks/03_bonus_experiments.ipynb` -> `results/grounding_dino_comparison.csv`, `results/prompt_study.csv`, `results/vocab_size.csv`, `figures/bonus1_accuracy_vs_speed.png`, `figures/bonus3_vocab_size.png`

## Deploying `app.py` to Hugging Face Spaces
1. Create a new **Gradio** Space on Hugging Face (`huggingface.co/new-space`, SDK: `Gradio`, Hardware: `CPU basic`).
2. Push `app.py`, `src/utils.py`, `src/__init__.py`, and a minimal `requirements.txt` (containing `ultralytics`, `gradio`, `torch`, `torchvision`, `pillow`, `opencv-python-headless`, `git+https://github.com/ultralytics/CLIP.git`).
3. Hugging Face Spaces will automatically build and expose a public Gradio URL.
