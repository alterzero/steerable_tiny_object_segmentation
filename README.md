# Steerable ridge filtering for real-time crack segmentation

Research code for a crack segmentation network on **CrackSeg9k**, targeting the *Journal of
Real-Time Image Processing*. The idea: a small branch predicts, at each decoder pixel, the
orientation and scale of a steerable Gaussian second-derivative (ridge) filter, so the network
filters *across* the crack instead of with a fixed isotropic kernel. The filter is built from
three fixed separable kernels, so it stays cheap and exports to ONNX/TensorRT.

The full experiment plan, with hypotheses, ablations and decision gates, is in
**[EXPERIMENTS.md](EXPERIMENTS.md)**.

## Layout
```
src/crackseg/
  data.py          CrackSeg9k indexing, stratified / leave-one-source-out splits, augmentation, corruptions
  models/blocks.py the proposed block (g2_ridge) and 11 comparison blocks for the kernel ablation
  models/steercracknet.py  encoder (timm) + light decoder + blocks
  models/bisenetv2.py      real-time baseline; other baselines come from segmentation_models_pytorch
  losses.py        BCE, Dice, focal, soft clDice
  metrics.py       IoU, F1, ODS/OIS, clDice, width-stratified recall
  engine.py        train / evaluate loops
tools/             prepare_data, train, evaluate, run_matrix, aggregate, benchmark,
                   data_audit (E0), robustness (E7), make_loso_matrix (E8), orientation_eval (E9),
                   probe_memory (GPU memory per model -> batch / accumulation advice)
configs/base.yaml  the shared recipe; configs/exp/*.yaml = one matrix per experiment
tests/             unit tests (steering math, metrics, every model in every matrix) + a pipeline smoke test
```

## Quick start
```bash
pip install -r requirements.txt
pytest -q                                   # ~30 s on CPU, uses synthetic cracks

# 1. data: download CrackSeg9k V4 from Harvard Dataverse (doi:10.7910/DVN/EGIEBY), then
python tools/prepare_data.py --images data/crackseg9k/<image folder> --masks data/crackseg9k/<mask folder> \
    --out splits --loso                     # check the printed per-source counts!

# 2. E0, before any training
python tools/data_audit.py --split splits/crackseg9k_s0/train.txt --out results/E0

# 3. screening run of the core ablation (decision gate)
python tools/run_matrix.py configs/exp/E2_kernel.yaml --seeds 0
python tools/benchmark.py --matrix configs/exp/E2_kernel.yaml --fp16 --onnx --out results/speed_E2.csv
python tools/aggregate.py runs/E2_kernel --ref g2_ridge --speed results/speed_E2.csv
```
Small GPU (8 GB)? Run `python tools/probe_memory.py configs/exp/E1_main.yaml` first; see EXPERIMENTS.md §4b.

One run by hand: `python tools/train.py --config configs/base.yaml --set model.block=g2_ridge seed=0 exp=dev name=try_s0`.
`--print` on `run_matrix.py` writes one command per line, for a cluster queue.

## Status
The code is tested on synthetic cracks only (CPU). No CrackSeg9k numbers exist yet. The CPU
speed numbers in EXPERIMENTS.md §4 are from random weights and only show relative cost.
