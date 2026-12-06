# Google Colab Training (G4 / L4 / A100 / H100)

This folder contains the Google Colab training and evaluation notebook for our best **SteerCrackNet** models on high-VRAM GPUs (such as Colab **G4**, **L4**, **A100**, or **H100**).

## Files

- [`SteerCrackNet_Colab_G4.ipynb`](SteerCrackNet_Colab_G4.ipynb) — End-to-end Colab notebook with:
  - GPU detection & TF32 / BF16 acceleration for G4 / A100 / L4 GPUs
  - Automatic fast local SSD dataset staging (avoids Google Drive I/O bottlenecks)
  - Automatic Windows-to-Linux split path normalization (`\` → `/`)
  - Preset dropdown for our best models:
    - `g2_ridge_best`: `SteerCrackNet (MobileNetV3-Large, G2-Ridge)` — **59.1% Crack IoU / 78.7% mIoU / 74.3% F1 / 69.6% OIS**
    - `g2_lerf_best`: `SteerCrackNet (MobileNetV3-Large, G2-LeRF)` — **76.4% clDice / 70.0% $R_{\text{thin}}$**
    - `g2_lerf_orient_best`: `SteerCrackNet (MobileNetV3-Large, G2-LeRF + L_orient)` — **58.8% Crack IoU / 10.5° orientation error**
  - Multi-seed training support (e.g., `SEEDS = "0,1,2"` for journal `mean ± std` reporting)
  - Automatic checkpoint sync to Google Drive + disconnect-safe resume from `last.pt`
  - Full evaluation on CrackSeg9k (`1,827` images), Subtle-Crack Benchmark (`451` images), orientation alignment (`tools/orientation_eval.py`), and G4 speed/ONNX export (`tools/benchmark.py`)

## Quick Start

1. **Upload the dataset once to Google Drive:**
   - Compress your local `dataset/` folder (`Images/`, `Final_Masks/Masks/`, `train.txt`, `test.txt`) as `dataset.zip` and upload it to Google Drive, e.g.:
     `MyDrive/CrackSeg9k/dataset.zip`
2. **Push your latest code to GitHub** (or copy the repo folder to `MyDrive/steerable_tiny_object_segmentation`).
3. **Open `SteerCrackNet_Colab_G4.ipynb` in Google Colab:**
   - Select **Runtime → Change runtime type → Hardware accelerator → G4** (or A100/L4).
   - Set `MODEL_PRESET`, `SEEDS`, and `DRIVE_DATASET_PATH` in the form fields.
   - Click **Runtime → Run all**.

## Recommended Settings for Colab G4

| Goal | `MODEL_PRESET` | `BATCH_SIZE` | `BASE_LR` | `TRAIN_CROP` | `USE_BF16` | `SEEDS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact Paper Reproduction** | `g2_ridge_best` | `16` | `1e-3` | `384` | `True` | `"0"` |
| **3-Seed Journal Mean ± Std** | `g2_ridge_best` | `16` | `1e-3` | `384` | `True` | `"0,1,2"` |
| **Max Thin-Crack Continuity** | `g2_lerf_best` | `16` | `1e-3` | `384` | `True` | `"0,1,2"` |
| **Fast High-Throughput G4 Run** | `g2_ridge_best` | `32` | `1.5e-3` (`AUTO_SCALE_LR=False`) | `384` or `512` | `True` | `"0"` |
