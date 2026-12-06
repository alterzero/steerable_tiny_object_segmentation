# Google Colab Training Notebooks (L4 / G4 / A100 / H100)

This folder contains two Google Colab notebooks for **SteerCrackNet**:

1. **[`SteerCrackNet_Colab_L4_Max.ipynb`](SteerCrackNet_Colab_L4_Max.ipynb)** *(Recommended for maximizing accuracy on NVIDIA L4 24 GB)*
   - Upgrades **both architecture and training recipe** beyond the local 8 GB laptop setup:
     - **Stronger ImageNet-21k SE-Calibrated Backbones:** `tf_efficientnetv2_s.in21k_ft_in1k`, `tf_efficientnetv2_m.in21k_ft_in1k`, `seresnext50_32x4d` (plus `l4_mbv3_max_recipe` to push the 3.4M real-time backbone to its limit)
     - **Wider Steerable Decoder:** `dec_mult=1.5`, steerable blocks at **strides `(2, 4, 8)`**, and **3 scales `sigmas=[0.75, 1.5, 3.0]`**
     - **Higher Resolution & Crack-Targeted Augmentations:** `448×448` / `512×512` crops, scale `[0.85, 1.75]`, foreground-biased cropping (`65%`), synthetic cast-shadow illumination gradients, gamma/contrast jitter
     - **Better Optimization:** Differential LR (`0.25×` encoder / `1.0×` decoder), **Model EMA (`0.999`)**, **150 epochs**, native **BF16 + TF32**, `batch_size=24`, auxiliary `0.1·L_orient`
     - **Evaluates BOTH Single-View (`thr=0.5`) AND 6× Multi-Scale Dihedral TTA** side-by-side against our local best paper baseline (`59.1%` Crack IoU / `78.7%` mIoU)

2. **[`SteerCrackNet_Colab_G4.ipynb`](SteerCrackNet_Colab_G4.ipynb)** *(Exact Paper Reproduction & 3-Seed `mean ± std` Runs)*
   - Matches the exact JRTIP paper architecture and training recipe (`mobilenetv3_large_100`, `384×384`, `batch_size=16`, `100` epochs) with multi-seed support (`SEEDS="0,1,2"`), ONNX export, and speed benchmarking.

## Direct Open-in-Colab Links (from GitHub)

- **L4 Max-Accuracy Notebook:**  
  https://colab.research.google.com/github/alterzero/steerable_tiny_object_segmentation/blob/main/colab/SteerCrackNet_Colab_L4_Max.ipynb
- **Exact Paper / Multi-Seed Notebook:**  
  https://colab.research.google.com/github/alterzero/steerable_tiny_object_segmentation/blob/main/colab/SteerCrackNet_Colab_G4.ipynb
