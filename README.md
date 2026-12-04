# 3D Vision: DUSt3R Camera Pose Estimation & InstantSplat Sparse-View 3DGS

3D computer vision pipeline covering two multi-view geometry and neural rendering tasks:
1. **Wide-Baseline & Video-Interpolated Camera Pose Estimation (`dust3r_inference.py`)**: Estimates world-to-camera (W2C) SE(3) relative poses using **DUSt3R** (`AsymmetricCroCo3DStereo` + global alignment) on both raw wide-baseline image pairs and video-interpolated intermediate sequences.
2. **Sparse-View 3D Gaussian Splatting (`InstantSplat/`)**: Reconstructs 3D scenes and synthesizes novel views from sparse input views (e.g., 3 views) without requiring COLMAP SfM preprocessing.

## Method Overview

### 1. DUSt3R Relative Pose Estimation
- Runs pairwise stereo inference (`dust3r_inference.py`) and global point-cloud/camera alignment (`GlobalAlignerMode`) for:
  - **Wide-baseline pairs** (`hw4_1_1.sh`)
  - **Interpolated video sequences** connecting wide-baseline endpoints (`hw4_1_2.sh`, `--use_original_endpoints`)
- Evaluates relative rotation (`R`) and translation (`T`) errors in Co3D-style SE(3) metrics (`eval.py`, `metrics.py`, `utils.py`).

### 2. InstantSplat Novel View Synthesis
- Uses `InstantSplat/render.py` (`hw4_2.sh`) to render held-out test views from sparse-view 3D Gaussian Splatting checkpoints (`n_views = 3`, `1000` optimization iterations).

## Quickstart

Due to CUDA/PyTorch dependency differences, use two separate virtual environments:
1. **DUSt3R environment:** Clone [naver/dust3r](https://github.com/naver/dust3r) into `./dust3r` and follow its environment setup.
2. **InstantSplat environment:** Follow the setup instructions inside `InstantSplat/README.md` (including compiling CUDA submodules under `InstantSplat/submodules/`).

### Run Inference & Evaluation
```bash
# Task 1a: Wide-baseline pair pose estimation
bash hw4_1_1.sh <index_txt> <data_root> <dust3r_ckpt> <save_pose_npy>

# Task 1b: Interpolated sequence pose estimation
bash hw4_1_2.sh <index_txt> <data_root> <interpolated_dir> <dust3r_ckpt> <save_pose_npy>

# Evaluate saved pose predictions
python eval.py \
  --index_txt_path <index_txt> \
  --gt_npy_path <gt_npy> \
  --pred_pose_path <save_pose_npy> \
  --eval_mode R

# Task 2: InstantSplat sparse-view rendering
bash hw4_download.sh
bash hw4_2.sh <scene_data_root> <output_dir>
```

## Project Structure

```text
├── dust3r_inference.py      # Wide-baseline & interpolated DUSt3R pose estimation
├── eval.py                  # Standalone SE(3) pose evaluation script
├── metrics.py               # Rotation & translation relative pose error metrics
├── utils.py                 # SE(3) matrix inversion & GT parsing helpers
├── args.py                  # CLI argument parser
├── scripts/dust3r/public/   # Reference scripts for pair/video inference & metrics
├── InstantSplat/            # Sparse-view 3DGS training & rendering codebase
├── hw4_1_1.sh / hw4_1_2.sh / hw4_2.sh
└── hw4_download.sh
```
