# Experiment plan: steerable ridge filtering for real-time crack segmentation

Target venue: *Journal of Real-Time Image Processing* (JRTIP). The paper has to prove two things:
the method is **more accurate on thin cracks**, and it **runs in real time on real hardware**.
Every experiment below serves one of these two claims. If an experiment does neither, cut it.

## 1. The claim, stated so it can fail

> A lightweight branch predicts, at each decoder location, the orientation and scale of a
> steerable Gaussian second-derivative (ridge) filter. Because the filter is built from three
> fixed separable kernels, this adds per-pixel adaptivity at almost the cost of a fixed
> convolution. We expect it to improve thin-crack recall and topology (clDice) over fixed
> kernels and over unconstrained adaptive kernels (deformable, snake, free-form dynamic),
> at a lower latency than the adaptive ones.

Hypotheses and the experiment that tests each:

| # | Hypothesis | Test | It fails if |
|---|---|---|---|
| H1 | Steering matters, not just the extra block | E2: `g2_ridge` vs `log` (same op, no steering) and `g2_bank` (fixed 8-angle bank) | `g2_ridge` ≤ `log` or ≤ `g2_bank` within seed noise |
| H2 | A ridge prior beats unconstrained adaptivity, at lower cost | E2: vs `dyn_free`, `dcn`, `dsconv` | they are as accurate *and* not slower |
| H3 | LeRF's smoothing kernel is the wrong primitive for detection | E2: `aniso_gauss` vs `g2_ridge` | `aniso_gauss` ≥ `g2_ridge` |
| H4 | The gain is on thin cracks | E1/E2: `recall_thin`, `cldice` | the gain appears only on wide cracks or only in mIoU |
| H5 | Real time on embedded hardware | E10 | below your target FPS on the target device |
| H6 | Orientation is learned without supervision | E9: angle error vs ground truth | error ≈ 45° (random) |

**Decision gate after E2 (one seed is enough to screen):** if H1 fails, the steerable idea is
not the contribution. Stop and rethink before spending GPU time on E3–E8.

## 2. Setup shared by all experiments

- **Data:** CrackSeg9k, Harvard Dataverse `doi:10.7910/DVN/EGIEBY`, **version V4**. Run
  `tools/prepare_data.py` and check that the printed per-source counts match the paper. File
  naming isn't documented, so the source is guessed from the filename prefix; if counts look
  wrong, pass `--source-map` with regex rules.
- **Split:** one fixed stratified 90/5/5 split per source (`splits/crackseg9k_s0`). Seeds vary
  the training only, so seed variance isn't mixed with split variance.
- **Recipe (same for every model):** 100 epochs, AdamW, lr 1e-3, cosine with 3 warm-up epochs,
  batch 16, crop 384, random scale 0.75–1.5, flips and 90° rotations, light colour jitter,
  BCE + Dice, AMP. ImageNet-pretrained encoders where the model has one. BiSeNetV2 trains from
  scratch, as in its paper; say so in the table.
- **Model selection:** best validation crack IoU; the test split is scored **once**, at the end.
- **Seeds:** 3 (0, 1, 2). Report mean ± std.
- **Metrics** (all computed by `src/crackseg/metrics.py`, also for external models):
  - mIoU, crack IoU, precision, recall, F1 at threshold 0.5 (pixels pooled over the test set)
  - ODS / OIS F1 (best fixed threshold for the dataset / per image). Report `tol=0`; add a
    `tol=2` table because older crack papers use it.
  - **clDice** (centre-line overlap): penalises broken cracks, which IoU barely notices.
  - **Width-stratified recall:** thin (1–2 px), medium (3–6 px), wide (≥ 7 px), from the
    distance transform of the ground truth. This is the direct test of the thin-crack claim.
  - Speed: parameters, GMACs, batch-1 latency (median), FPS. **Latency is the honest cost**:
    GMACs leave out the elementwise work of dynamic kernels (see E10).
- **Statistics:** paired Wilcoxon test on per-image IoU (averaged over seeds) against the
  reference row, Holm-corrected (`tools/aggregate.py --ref`). Report effect size too.

> Watch the gap between ODS and OIS. On the smoke data, a model that missed one thin crack
> scored ODS 0.80 but OIS 0.56: pooled metrics are dominated by images with wide cracks.
> If the same gap shows up on CrackSeg9k, it supports the thin-crack story. Report both.

## 3. Experiments

### E0: Data audit and resolution ceiling (no training, ~1 h CPU)
```
python tools/data_audit.py --split splits/crackseg9k_s0/train.txt --out results/E0
```
- **Table 1:** per source: images, empty-mask share, crack-pixel share, crack width p10/p50/p90,
  share of thin cracks.
- **Figure:** resolution ceiling. Downsample each GT mask to stride s, upsample back, score it.
  It shows how much a decoder that stops at stride s loses before learning anything.
- **Decision:** set `model.out_stride`. On synthetic cracks, stride 8 kept almost no thin
  cracks (recall 0.5%) and stride 2 kept about half (47%). If CrackSeg9k looks similar, that
  justifies the stride-2 decoder and is a good motivating figure.
- **Check:** the CrackSeg9k paper benchmark suggests SDNET2018 has no crack pixels. If so, it
  only adds false-positive tests. Report results with and without it.

### E1: Main comparison (`configs/exp/E1_main.yaml`, 8 trained models × 3 seeds)
| Group | Models |
|---|---|
| Ours | SteerCrackNet-R18, SteerCrackNet-MBV3 (fast variant) |
| Real-time, general | BiSeNetV2, SegFormer-B0, DeepLabV3+ (MobileNetV2), LinkNet-R18, U-Net-R18 |
| Real-time, external repos | PIDNet-S, DDRNet-23-slim |
| Crack-specific, external repos | DeepCrack, DSCNet (full network) |
| Accuracy reference (not real time) | U-Net++-R34 |

External models are trained in their official code on **our split files** and then exported as
probability PNGs (16-bit preferred), so every number comes from one metric implementation:
```
python tools/evaluate.py --pred-dir preds/pidnet_s_s0 --split splits/crackseg9k_s0/test.txt --out runs/E1_main/pidnet_s_s0
```
- **Table 2:** accuracy + speed for all models. **Figure:** Pareto plot, FPS (E10 device) vs
  clDice and vs thin recall.
- **Table 7:** per-source crack IoU (`aggregate.py --by-source iou_crack`).

### E2: Kernel family, the core ablation (`E2_kernel.yaml`, 12 × 3)
Only `model.block` changes; placement (strides 4 and 8) and everything else stay fixed.

| Row | What it isolates |
|---|---|
| `none` | plain decoder |
| `conv` | extra capacity in the same place, no adaptivity |
| `strip` | fixed elongated kernels (1×9 + 9×1) |
| `g2_bank` | fixed 8-angle ridge bank, max over angle; oriented but not predicted |
| `log` | **ours with steering off** (isotropic LoG, per-pixel scale only) |
| `iso_gauss` | per-pixel isotropic smoothing |
| `aniso_gauss` | **LeRF-style** steered anisotropic Gaussian |
| `dyn_free` | per-pixel free k×k kernel (involution-style) |
| `dcn` | deformable conv v2 |
| `dsconv` | dynamic snake conv (our re-implementation of the DSCNet op) |
| **`g2_ridge`** | **ours** |
| `g2_ridge_aniso` | ours + steered smoothing along the crack |

- **Table 3:** accuracy columns + latency from `tools/benchmark.py --matrix configs/exp/E2_kernel.yaml`.
- `dsconv` is a re-implementation; check it against the official DSCNet code before you call it
  DSCNet in the paper. The full DSCNet network belongs in E1.

### E3: Placement (`E3_placement.yaml`, 8 × 3)
Block at decoder strides {none, 2, 4, 8, 16, 4+8, 2+4+8, all}. Pick the cheapest placement that
keeps the gain; latency grows fast at stride 2. `at_4_8` is the same configuration as E2's
`g2_ridge`, and `at_none` matches E2's `none`, so you can copy those runs instead of retraining.

### E4: Design of the block (`E4_design.yaml`, 9 × 3)
- orientation encoding: double-angle (cos 2θ, sin 2θ) vs direct θ, which wraps at π
- scales σ: {1}, {2}, {1, 2}, {1, 2, 4}
- orientation groups: 1, 4, 16
- what predicts the parameters: features, image only, or both. "Image only" is the LeRF-like
  option and could later become a lookup table (LUT). Treat it as future work unless it wins.

### E5: Loss (`E5_loss.yaml`, 7 × 3)
BCE, BCE+Dice, Focal+Dice, weighted BCE, BCE+Dice+clDice, each **with and without the block**.
Without the crossed rows, a reviewer can say the gain comes from the loss, not the block.

### E6: Architecture and speed trade-off (`E6_arch.yaml`, 8 × 3)
Encoder (ResNet18/34, MobileNetV3-L, EfficientNet-B0), output stride 2 vs 4 (compare with E0),
context module on/off, and inference at 320 and 256 px (trained at the matching scale; always
scored at full resolution). These points go on the Pareto figure.

### E7: Robustness (no training)
```
python tools/robustness.py runs/E1_main --split splits/crackseg9k_s0/test.txt
python tools/aggregate.py runs/E1_main --tag test_motion9
```
Gaussian noise, Gaussian blur, motion blur (drone movement), JPEG 50/20, brightness 0.5/1.5.
**Table 9:** relative drop in clDice per corruption.

### E8: Cross-source generalisation (leave one source out)
```
python tools/prepare_data.py ... --loso
python tools/make_loso_matrix.py --out configs/exp/E8_loso.yaml --skip SDNET2018
python tools/run_matrix.py configs/exp/E8_loso.yaml
```
Train on all sources but one, test on the held-out source; ours vs `none` vs U-Net-R18.
This answers "does it only work on images like the training set?". Field deployment means new
surfaces.

### E9: Does the block learn crack orientation? (no training)
```
python tools/orientation_eval.py --run runs/E1_main/ours_r18_s0 --split splits/crackseg9k_s0/test.txt
```
Angle error between predicted θ and the ground-truth crack direction (structure tensor of the
mask, at skeleton pixels); 45° means random. Also saves panels: image | GT | prediction |
θ as hue. Orientation is never supervised, so a low error supports H6. A high error is still
worth reporting: it would mean the block helps for a reason other than orientation.

### E10: Deployment (the JRTIP-specific part)
```
python tools/benchmark.py --matrix configs/exp/E10_deploy.yaml --size 416 --fp16 --onnx --out results/speed_E10.csv
trtexec --onnx=results/onnx/ours_r18.onnx --fp16 --saveEngine=ours_r18.engine   # printed by the script
```
- Devices: one desktop GPU (e.g. RTX 3090/4090) and one embedded device (e.g. Jetson Orin
  Nano/NX). An embedded number is what makes this a JRTIP paper rather than a general CV paper.
- Protocol: batch 1, 400×400 padded to 416, 50 warm-up runs, median of 300, PyTorch FP32/FP16
  and TensorRT FP16. Report with and without pre/post-processing, plus power mode on Jetson.
- Note for the paper: deformable conv (`dcn`) cannot be exported to ONNX with the standard
  exporter; that is a real deployment cost of that family.

## 4. What I already measured (CPU only, no training, not paper numbers)

ONNX Runtime on a 4-core CPU, batch 1, 416×416, ResNet18 encoder, random weights:

| Block | ONNX CPU ms | PyTorch CPU ms | GMACs |
|---|---|---|---|
| none | 35.7 | 60.4 | 7.06 |
| **g2_ridge (separable)** | **44.7** | 88.3 | 7.37 |
| dyn_free | 108.4 | 167.4 | 7.32 |
| dsconv | 145.1 | 119.5 | 7.37 |
| aniso_gauss (LeRF-style) | 157.8 | 206.7 | 7.15 |
| dcn | export fails | 220.8 | 7.36 |

Two early lessons: (1) GMACs are almost identical across rows while latency differs 4×, so
report latency; (2) the first, dense 13×13 version of our block cost +74% PyTorch CPU latency
(129 vs 75 ms in the same run) and could not be exported to ONNX. The separable version costs
+46% in PyTorch and +25% in ONNX Runtime, and exports. Measure all of this again on the GPU and
Jetson; CPU timings with 30 iterations are noisy.

## 5. Compute budget and priority

Rough estimate, not measured: ResNet18 at 384², 100 epochs on ~8.3k images is about
2–3 GPU-hours on an RTX 3090-class card. The full plan is ~190 runs ≈ 400–550 GPU-hours.

| Tier | Experiments | Runs | When |
|---|---|---|---|
| 1, screening | E0; E2 with seed 0 only | 12 | first week; **decision gate** |
| 2, minimum paper | E1, E2 (3 seeds), E3, E10, E9 | ~85 | if H1 holds |
| 3, strong paper | E4, E5, E6, E7, E8 | ~105 | after Tier 2 |

Cut list if compute is tight: E4 groups, E6 EfficientNet, E5 focal. Never cut: E0, E2, E10.

## 6. Tables and figures this produces

1. Dataset statistics (E0) · 2. Main comparison with speed (E1+E10) · 3. Kernel ablation (E2)
· 4. Placement (E3) · 5. Block design (E4) · 6. Loss × block (E5) · 7. Per-source (E1)
· 8. Leave-one-source-out (E8) · 9. Robustness (E7) · 10. Deployment (E10)
· Figures: resolution ceiling (E0), Pareto FPS vs clDice (E1/E6), orientation maps (E9),
qualitative thin-crack examples.
