import os
import sys
import torch
import numpy as np
import logging
import warnings
import gc
from tqdm import tqdm
import glob
from utils import closed_form_inverse_se3

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DUST3R_PARENT_DIR = os.path.join(SCRIPT_DIR, 'dust3r')
if DUST3R_PARENT_DIR not in sys.path:
    sys.path.append(DUST3R_PARENT_DIR)

from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

from utils import get_c2w_rotation_from_gt_dict, get_c2w_translation_from_gt_dict, set_random_seeds
from args import parse_args
from metrics import se3_to_relative_pose_error, print_summary_report


def load_dust3r_model(device, model_path_arg):
    print(f"Loading Dust3R model from {model_path_arg}...")
    return AsymmetricCroCo3DStereo.from_pretrained(model_path_arg).to(device)


def _frame_index(path):
    try:
        return int(os.path.basename(path).split('frame')[-1].split('.')[0])
    except ValueError:
        return -1


def load_samples_from_files(index_txt_path, gt_npy_path, data_root, interpolated_dir, use_original_endpoints, test_only=False):
    samples = []
    gt_data_dict = {}

    if not test_only:
        print(f"Loading GT from: {gt_npy_path}")
        if not gt_npy_path or not os.path.exists(gt_npy_path):
            raise FileNotFoundError(f"GT .npy file not found: {gt_npy_path}. (Use --test_only if no GT is available)")
        try:
            gt_data_dict = np.load(gt_npy_path, allow_pickle=True).item()
            print(f"Loaded {len(gt_data_dict)} GT entries.")
        except Exception as e:
            raise IOError(f"Could not load or parse .npy file: {e}")
    else:
        print("Running in --test_only mode (skipping GT).")

    print(f"Loading samples from: {index_txt_path}")
    if not os.path.exists(index_txt_path):
        raise FileNotFoundError(f"Index .txt file not found: {index_txt_path}")

    with open(index_txt_path, 'r') as f:
        lines = f.readlines()
    data_started = False
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('idx img1 img2'):
            data_started = True
            continue
        if not data_started or line.startswith('---'):
            continue

        parts = line.split()
        if len(parts) >= 3:
            idx_key_str = parts[0]
            try:
                idx_key_int = int(idx_key_str)
                gt_data_for_sample = gt_data_dict.get(idx_key_int)
                if not test_only and gt_data_for_sample is None:
                    print(f"Warning: idx {idx_key_str} not found in GT .npy; continuing without GT.")

                image_paths = []
                original_img1_rel_path = parts[1]
                original_img2_rel_path = parts[2]

                if use_original_endpoints:
                    # Mode 3: Combined
                    if not data_root or not interpolated_dir:
                            raise ValueError("--use_original_endpoints requires both --data_root and --interpolated_dir")
                    img1_path = os.path.join(data_root, original_img1_rel_path)
                    img2_path = os.path.join(data_root, original_img2_rel_path)
                    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
                        raise FileNotFoundError(f"Original endpoint image not found: {img1_path} or {img2_path}")

                    scene_img_dir = os.path.join(interpolated_dir, idx_key_str, 'dynamicrafter')
                    if not os.path.isdir(scene_img_dir):
                        raise FileNotFoundError(f"Interpolated dir not found: {scene_img_dir}")
                    sorted_pngs = sorted(glob.glob(os.path.join(scene_img_dir, "*.png")), key=_frame_index)
                    if len(sorted_pngs) < 3:
                        raise ValueError(f"Expected >= 3 frames in {scene_img_dir}, found {len(sorted_pngs)}")
                    image_paths = [img1_path] + sorted_pngs[1:-1] + [img2_path]

                elif interpolated_dir:
                    scene_img_dir = os.path.join(interpolated_dir, idx_key_str, 'dynamicrafter')
                    if not os.path.isdir(scene_img_dir):
                        raise FileNotFoundError(f"Interpolated dir not found: {scene_img_dir}")
                    sorted_pngs = sorted(glob.glob(os.path.join(scene_img_dir, "*.png")), key=_frame_index)
                    if len(sorted_pngs) < 2:
                        raise ValueError(f"Expected >= 2 frames in {scene_img_dir}")
                    image_paths = [sorted_pngs[:]]

                elif data_root:
                    img1_path = os.path.join(data_root, original_img1_rel_path)
                    img2_path = os.path.join(data_root, original_img2_rel_path)
                    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
                        raise FileNotFoundError(f"Original image not found: {img1_path} or {img2_path}")
                    image_paths = [img1_path, img2_path]
                else:
                    raise ValueError("No valid image source configured (--data_root or --interpolated_dir).")

                samples.append({
                    'scene_name': idx_key_str,
                    'image_paths': image_paths,
                    'gt': gt_data_for_sample,
                })

            except Exception as e:
                print(f"Warning: Error processing line for idx '{idx_key_str}': {e}. Skipping sample.")

    print(f"Loaded {len(samples)} valid samples to process.")
    if len(samples) == 0:
        raise ValueError("No valid samples loaded. Check file paths and content.")
    return samples


def read_gt_dict(gt_raw):
    if gt_raw is None:
        return None
    gt_c2w_rot1 = get_c2w_rotation_from_gt_dict(gt_raw['img1'])
    gt_c2w_rot2 = get_c2w_rotation_from_gt_dict(gt_raw['img2'])
    gt_c2w_rot_pair = np.stack([gt_c2w_rot1, gt_c2w_rot2], axis=0)  # (2, 3, 3)

    gt_c2w_tvec1 = get_c2w_translation_from_gt_dict(gt_raw['img1'], gt_c2w_rot1)
    gt_c2w_tvec2 = get_c2w_translation_from_gt_dict(gt_raw['img2'], gt_c2w_rot2)
    gt_c2w_tvec_pair = (
        np.stack([gt_c2w_tvec1, gt_c2w_tvec2], axis=0)
        if gt_c2w_tvec1 is not None and gt_c2w_tvec2 is not None
        else None
    )

    gt_rot_tensor = torch.from_numpy(gt_c2w_rot_pair).to(torch.float64)
    gt_tvec_tensor = (
        torch.from_numpy(gt_c2w_tvec_pair).to(torch.float64)
        if gt_c2w_tvec_pair is not None
        else torch.full((2, 3), float('nan'))
    )
    return torch.cat([gt_rot_tensor, gt_tvec_tensor.unsqueeze(-1)], dim=2)


def inference_one_scene(model, sample, device, args):
    scene_name = sample['scene_name']
    image_paths = sample['image_paths']
    gt_data_raw = sample['gt']

    images = load_images(image_paths, size=args.dust3r_image_size)
    pairs = make_pairs(images, scene_graph='complete')
    output = inference(pairs, model, device)
    if len(images) == 2:
        scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PairViewer)
    else:
        scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
        scene.compute_global_alignment(
            init="mst",
            niter=args.dust3r_align_niter,
            schedule=args.dust3r_align_schedule,
            lr=args.dust3r_align_lr,
        )

    poses_np_cpu = [p.detach().cpu().numpy() for p in scene.get_im_poses()]
    if len(poses_np_cpu) != len(image_paths):
        raise ValueError(
            f"Expected {len(image_paths)} poses from DUST3R for {scene_name}, got {len(poses_np_cpu)}."
        )

    pred_extrinsic = np.stack(poses_np_cpu, axis=0)  # (S, 4, 4) C2W
    gt_pose = read_gt_dict(gt_data_raw)
    return pred_extrinsic, gt_pose


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    set_random_seeds(args.seed)
    model = load_dust3r_model(device, args.model_path)
    
    samples_to_process = load_samples_from_files(
        args.index_txt_path, args.gt_npy_path, args.data_root, args.interpolated_dir, args.use_original_endpoints, args.test_only
    )


    all_r_errors = []
    all_t_errors = []
    all_predicted_poses = {}

    for sample in tqdm(samples_to_process, desc="Processing Samples"):
        pred_extrinsic, gt_c2w_se3_pair = inference_one_scene(model, sample, device, args)
        pred_extrinsic = torch.from_numpy(pred_extrinsic).to(device)

        pred_c2w_pair = pred_extrinsic[[0, -1]]  # (2, 4, 4) C2W endpoints

        if gt_c2w_se3_pair is None:
            gt_c2w_se3_pair = torch.full((2, 3, 4), float('nan'), device=device, dtype=pred_extrinsic.dtype)
        else:
            gt_c2w_se3_pair = gt_c2w_se3_pair.to(device)

        add_row_gt = torch.tensor([0, 0, 0, 1], device=device, dtype=gt_c2w_se3_pair.dtype).expand(2, 1, 4)
        gt_c2w_4x4_pair = torch.cat((gt_c2w_se3_pair, add_row_gt), dim=1)

        all_predicted_poses[sample['scene_name']] = pred_c2w_pair.detach().cpu().numpy()
        r_err, t_err = se3_to_relative_pose_error(pred_c2w_pair, gt_c2w_4x4_pair, 2)
        all_r_errors.append(r_err.item())
        all_t_errors.append(t_err.item())

    if args.save_pose_path:
        try:
            output_dir = os.path.dirname(args.save_pose_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            print(f"\nSaving {len(all_predicted_poses)} predicted poses to {args.save_pose_path}...")
            np.save(args.save_pose_path, all_predicted_poses)
        except Exception as e:
            print(f"\nWarning: Could not save predicted poses to {args.save_pose_path}. Error: {e}")

    print_summary_report(all_r_errors, all_t_errors, args.eval_mode)
    print(f"\nEvaluation finished. Model: {args.model_path}")


if __name__ == "__main__":
    # (Dependency checks)
    for pkg in ['numpy', 'torch', 'scipy', 'tqdm']: # Added tqdm
        try: __import__(pkg)
        except ImportError: print(f"Error: Dependency '{pkg}' not found."); sys.exit(1)
    args = parse_args()
    main()
