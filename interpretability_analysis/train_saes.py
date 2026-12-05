import argparse
import csv
from datetime import datetime
import math
import os
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm
import torchvision.transforms.functional as TVF

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from common_utils import (
    infer_ratopk_points_from_state_dict,
    infer_sae_dims_from_state_dict,
    normalize_for_sam3_backbone,
)

# Import custom SAM3 Faster RCNN components
from models.sam3_rcnn_v2 import build_sam3_fasterrcnn, sam3_resize_longest_side_and_pad_square

from overcomplete import TopKSAE
from custom_saes import (
    RATopKSAE, 
    OMPSAE, 
    MpSAE as MPSAE,
    # Block-Sparse Featurizers (Goodfire AI: https://github.com/goodfire-ai/block-sparse-featurizer)
    VanillaBSF,
    GrassmannianBSF
)
# Rename it so it doesn't clash with the function name on this script
from overcomplete.sae.train import train_sae as lib_train_sae


from overcomplete.metrics import (
    r2_score,
    avg_l2_loss,
    l1,
    dead_codes,
    relative_avg_l2_loss,
    hoyer,
    dictionary_collinearity,
    hungarian_loss,
    cosine_hungarian_loss,
)

# overcomplete 0.3.0 renamed or removed sparsity_eps in favor of l0_eps
#try:
#    from overcomplete.metrics import sparsity_eps
#except ImportError:
#    try:
from overcomplete.metrics import l0_eps as sparsity_eps
#    except ImportError:
#        def sparsity_eps(x, dims=None, threshold=1e-6):
#            if dims is None:
#                return torch.mean((torch.abs(x) <= threshold).float())
#            return torch.mean((torch.abs(x) <= threshold).float(), dims)


class ImagePathDataset(Dataset):
    def __init__(self, image_paths, target_size=1008):
        self.image_paths = image_paths
        self.target_size = target_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        img_t = TVF.to_tensor(img)
        img_padded, _, _ = sam3_resize_longest_side_and_pad_square(img_t, target_size=self.target_size)
        return img_padded

def get_data_splits(base_dir, seed=42):
    base_path = Path(base_dir)
    
    def get_images(folder):
        paths = [str(p) for ext in ('*.jpg', '*.png') for p in (base_path / folder).glob(ext)]
        return sorted(paths, key=lambda p: os.path.basename(p))
        
    train_files = get_images("train")
    test_files = get_images("test")
    val_files_all = get_images("val")
    
    random.seed(seed)
    random.shuffle(val_files_all)
    
    mid_point = len(val_files_all) // 2
    
    # Train: All train + 100% test
    # Val: 50% random val
    # Test: Remaining 50% val
    return (
        train_files + test_files,
        val_files_all[:mid_point],
        val_files_all[mid_point:]
    )


def extract_box_head_spatial_grid(sam3_model, batch_imgs, grid_size=28, box_size=98.4375):
    """
    Given batch_imgs of shape (B, 3, 1008, 1008) on device:
    1. Normalizes batch_imgs with backbone mean/std.
    2. Runs backbone to get FPN feature maps.
    3. Constructs a regular grid_size x grid_size (default 28x28 = 784) grid of boxes over 1008x1008.
    4. Pools with box_roi_pool and runs box_head -> (B * 784, 1024).
    5. Returns spatial tensor of shape (B, 1024, grid_size, grid_size).
    """
    device = batch_imgs.device
    B = batch_imgs.shape[0]

    mean_val = getattr(sam3_model.backbone, "image_mean", [0.5, 0.5, 0.5])
    std_val = getattr(sam3_model.backbone, "image_std", [0.5, 0.5, 0.5])
    mean = torch.tensor(mean_val, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_val, device=device).view(1, 3, 1, 1)
    norm_imgs = (batch_imgs - mean) / std

    fpn_feats = sam3_model.backbone(norm_imgs)

    stride = 1008.0 / float(grid_size)
    half = box_size / 2.0

    boxes_coords = []
    for r in range(grid_size):
        cy = (r + 0.5) * stride
        y1 = max(0.0, cy - half)
        y2 = min(1008.0, cy + half)
        for c in range(grid_size):
            cx = (c + 0.5) * stride
            x1 = max(0.0, cx - half)
            x2 = min(1008.0, cx + half)
            boxes_coords.append([x1, y1, x2, y2])

    grid_boxes = torch.tensor(boxes_coords, dtype=torch.float32, device=device)
    boxes_list = [grid_boxes for _ in range(B)]
    image_shapes = [(1008, 1008) for _ in range(B)]

    pooled = sam3_model.roi_heads.box_roi_pool(fpn_feats, boxes_list, image_shapes)
    box_feats = sam3_model.roi_heads.box_head(pooled)  # (B * 784, 1024)

    spatial_feats = box_feats.view(B, grid_size, grid_size, 1024).permute(0, 3, 1, 2).contiguous()
    return spatial_feats

def extract_and_cache_features(model, image_paths, cache_path, device, batch_size=1, target_layer="fpn", fpn_level="0"):
    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        return torch.load(cache_path, weights_only=False)

    if not image_paths or len(image_paths) == 0:
        raise ValueError(
            f"Cannot extract features to '{cache_path}': no images found in the dataset folder. "
            "Please specify the dataset path using --base_image_dir or --dataset_path."
        )

    print(f"Extracting features ({target_layer}) to {cache_path} from {len(image_paths)} images...")
    dataset = ImagePathDataset(image_paths)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    activations = []

    if target_layer == "box_head":
        rng = np.random.default_rng(42)
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Extracting (box_head)"):
                batch_dev = batch.to(device)
                B = len(batch)

                # 1. Collect live RPN proposal box_head activations
                live_box_feats = []
                def box_hook(module, input, output):
                    live_box_feats.append(output.detach().cpu())

                handle = model.roi_heads.box_head.register_forward_hook(box_hook)
                try:
                    _ = model([img for img in batch_dev])
                finally:
                    handle.remove()

                if live_box_feats:
                    cat_live = torch.cat(live_box_feats, dim=0)
                    cat_live = cat_live[: 256 * B]
                    activations.append(cat_live)

                # 2. Extract regular grid features
                grid_feat = extract_box_head_spatial_grid(model, batch_dev, grid_size=28)
                grid_flat = grid_feat.view(B, 1024, -1).permute(0, 2, 1).contiguous().view(-1, 1024).cpu()
                n_sub = min(256 * B, len(grid_flat))
                sel_idx = rng.choice(len(grid_flat), size=n_sub, replace=False)
                activations.append(grid_flat[sel_idx])
    else:
        def hook_fn(module, input, output):
            feat = output[fpn_level].detach().cpu()
            B, C, H, W = feat.shape
            feat = feat.view(B, C, -1).permute(0, 2, 1).contiguous().view(-1, C)
            activations.append(feat)

        handle = model.backbone.register_forward_hook(hook_fn)
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Extracting (fpn level {fpn_level})"):
                batch = batch.to(device)
                _ = model.backbone(normalize_for_sam3_backbone(model, batch))
        handle.remove()

    all_features = torch.cat(activations, dim=0)
    print(f"Extracted features shape: {all_features.shape}")

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(all_features, cache_path)
    return all_features

def get_lr_scheduler(optimizer, warmup_steps, total_steps, initial_lr, base_lr):
    # Warmup for 5% of total steps starting from base_lr / 10
    warmup_scheduler = LinearLR(
        optimizer, 
        start_factor=initial_lr / base_lr, 
        end_factor=1.0, 
        total_iters=warmup_steps
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, 
        T_max=total_steps - warmup_steps
    )
    return SequentialLR(
        optimizer, 
        schedulers=[warmup_scheduler, cosine_scheduler], 
        milestones=[warmup_steps]
    )

def custom_criterion(x, x_hat, z_pre, z, dictionary, k_aux=64, alpha=1/32):
    mse = torch.nn.functional.mse_loss(x, x_hat)
    if z_pre is not None and dictionary is not None and z_pre.shape == z.shape:
        G = z.shape[1]
        D_total = dictionary.shape[0]

        # 1. Standard 1D SAE (TopKSAE / RATopKSAE / OMPSAE / MPSAE)
        if D_total == G:
            dead_mask = (z == 0).all(dim=0)
            n_dead = int(dead_mask.sum().item())
            if n_dead > 0:
                residual = (x - x_hat).detach()
                z_pre_dead = z_pre[:, dead_mask]
                dict_dead = dictionary[dead_mask]
                k_curr = min(k_aux, n_dead)
                vals, idx = torch.topk(z_pre_dead, k=k_curr, dim=-1)
                z_aux = torch.zeros_like(z_pre_dead).scatter_(1, idx, torch.relu(vals))
                res_hat = z_aux @ dict_dead
                aux_loss = torch.nn.functional.mse_loss(residual, res_hat)
                return mse + alpha * aux_loss

        # 2. Block-Sparse Featurizers (VanillaBSF / GrassmannianBSF)
        elif D_total % G == 0 and D_total > G:
            group_size = D_total // G
            dead_mask = (z == 0).all(dim=0)
            n_dead = int(dead_mask.sum().item())
            if n_dead > 0:
                residual = (x - x_hat).detach()
                z_pre_dead = z_pre[:, dead_mask]  # (B, n_dead)
                dict_blocks = dictionary.view(G, group_size, -1)  # (G, group_size, D)
                dict_dead = dict_blocks[dead_mask]  # (n_dead, group_size, D)

                k_curr = min(k_aux, n_dead)
                vals, idx = torch.topk(z_pre_dead, k=k_curr, dim=-1)
                # Safe straight-through gate: bounded gradient when vals ~ 0
                st_gate = vals / vals.detach().clamp_min(1e-2)
                scale = torch.zeros_like(z_pre_dead).scatter_(1, idx, st_gate)
                proj_dead = torch.einsum('bd, nsd -> bns', residual, dict_dead)
                res_blocks = torch.einsum('bns, nsd -> bnd', proj_dead, dict_dead)
                res_hat = (res_blocks * scale.unsqueeze(-1)).sum(dim=1)
                aux_loss = torch.nn.functional.mse_loss(residual, res_hat)
                return mse + alpha * aux_loss

    return mse

def save_records_to_csv(filepath, records):
    """Saves or appends a list of dict records to a CSV file."""
    if not records:
        return
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    file_exists = os.path.exists(filepath) and os.path.getsize(filepath) > 0
    keys = list(records[0].keys())
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if not file_exists:
            writer.writeheader()
        writer.writerows(records)
    print(f"Logged {len(records)} record(s) to CSV: {filepath}")

def train_sae(model, name, train_tensor, val_tensor, args, device, logger, results_dir="./interpretability_analysis/results"):
    print(f"--- Training {name} ---")
    model.to(device)

    if logger and args.logger == "wandb":
        import wandb
        wandb.define_metric(f"{name}/epoch")
        wandb.define_metric(f"{name}/*", step_metric=f"{name}/epoch")
    
    train_dataset = TensorDataset(train_tensor)
    val_dataset = TensorDataset(val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(0.05 * total_steps))
    
    print(f"Training info: {len(train_dataset):,} samples | Batch size: {args.batch_size} | Steps per epoch: {steps_per_epoch:,} | Total epochs: {args.epochs}", flush=True)

    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_steps, 3e-5, args.lr)

    history_records = []

    for epoch in range(args.epochs):
        print(f"\n[Epoch {epoch+1}/{args.epochs}] Running {steps_per_epoch:,} steps...", flush=True)
        # Use overcomplete's implemented method for one epoch at a time to maintain our custom logging/validation
        logs = lib_train_sae(
            model=model,
            dataloader=train_loader,
            criterion=custom_criterion,
            optimizer=optimizer,
            scheduler=scheduler, # Step scheduler per batch automatically inside train_sae
            nb_epochs=1,
            clip_grad=1.0,
            monitoring=1,
            device=device
        )
        
        train_loss = logs['avg_loss'][0] if 'avg_loss' in logs and len(logs['avg_loss']) > 0 else 0.0
        
        # Normalize decoder atoms if model supports it (e.g. VanillaBSF)
        if hasattr(model, 'normalize_decoder') and callable(model.normalize_decoder):
            model.normalize_decoder()
        
        # Evaluation every epoch
        model.eval()
        with torch.no_grad():
            # Get full val batch for metric calculation if it fits in memory, else batched
            # For simplicity, calculate on a large subset
            val_step = max(1, len(val_tensor) // 10000)
            train_step = max(1, len(train_tensor) // 10000)
            val_batch = val_tensor[::val_step][:10000].to(device)
            train_batch_subset = train_tensor[::train_step][:10000].to(device)
            
            # forward returns (z_pre, z, x_hat)
            _, val_z, val_recon = model(val_batch)
            _, train_z, train_recon = model(train_batch_subset)

            def _get_mean(m):
                if isinstance(m, torch.Tensor):
                    return float(m.float().mean().item())
                elif hasattr(m, 'item'):
                    return float(m.item())
                return float(m)

            def _get_dead_count(m):
                if isinstance(m, torch.Tensor):
                    if m.numel() > 1:
                        return float((m > 0).sum().item())
                    return float(m.item())
                elif hasattr(m, 'item'):
                    return float(m.item())
                return float(m)

            collin_val = 0.0
            dict_tensor = None
            if hasattr(model, 'get_dictionary') and callable(model.get_dictionary):
                dict_tensor = model.get_dictionary()
            elif hasattr(model, 'dictionary'):
                dict_tensor = model.dictionary

            if dict_tensor is not None:
                try:
                    c_out = dictionary_collinearity(dict_tensor)[0]
                    collin_val = _get_mean(c_out)
                except Exception as e:
                    pass

            # Compute metrics
            r2_val = _get_mean(r2_score(val_batch, val_recon))
            l2_train = _get_mean(avg_l2_loss(train_batch_subset, train_recon))
            l2_val = _get_mean(avg_l2_loss(val_batch, val_recon))
            rel_l2_val = _get_mean(relative_avg_l2_loss(val_batch, val_recon))
            l1_tr = _get_mean(l1(train_z))
            sparsity_v = _get_mean(sparsity_eps(val_z))
            dead_c_v = _get_dead_count(dead_codes(val_z))
            hoyer_v = _get_mean(hoyer(val_z))

            metrics = {
                f"{name}/epoch": epoch + 1,
                f"{name}/train_loss": train_loss,
                f"{name}/lr": scheduler.get_last_lr()[0],
                f"{name}/r2_score_val": r2_val,
                f"{name}/avg_l2_loss_train": l2_train,
                f"{name}/avg_l2_loss_val": l2_val,
                f"{name}/l1_train": l1_tr,
                f"{name}/sparsity_eps_val": sparsity_v,
                f"{name}/dead_codes_val": dead_c_v,
                f"{name}/relative_avg_l2_loss_val": rel_l2_val,
                f"{name}/hoyer_val": hoyer_v,
                f"{name}/dictionary_collinearity_val": collin_val,
            }

            # Epoch record for CSV history
            epoch_record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_name": name,
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 6),
                "lr": scheduler.get_last_lr()[0],
                "r2_score_val": round(r2_val, 6),
                "avg_l2_loss_train": round(l2_train, 6),
                "avg_l2_loss_val": round(l2_val, 6),
                "relative_avg_l2_loss_val": round(rel_l2_val, 6),
                "l1_train": round(l1_tr, 6),
                "sparsity_eps_val": round(sparsity_v, 4),
                "dead_codes_val": round(dead_c_v, 4),
                "hoyer_val": round(hoyer_v, 6),
                "dictionary_collinearity_val": round(collin_val, 6),
            }
            history_records.append(epoch_record)

            if logger:
                if args.logger == "wandb":
                    logger.log(metrics)
                elif args.logger == "tensorboard":
                    for k, v in metrics.items():
                        logger.add_scalar(k, v, epoch)

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            print(f"Epoch {epoch+1}/{args.epochs} - Validation R2: {metrics[f'{name}/r2_score_val']:.4f}")

    # Write training history to CSV
    is_bsf = "BSF" in name
    block_sz = getattr(args, "block_size", 4) if is_bsf else 1
    n_concepts = int(getattr(model, "nb_concepts", getattr(model, "n_groups", 0)))
    hidden_dim_model = n_concepts * block_sz if is_bsf else n_concepts
    eff_exp = (
        args.sae_1d_expansion_factor
        if (not is_bsf and getattr(args, "sae_1d_expansion_factor", None) is not None)
        else args.expansion_factor
    )
    active_scalars = int(args.k * block_sz) if is_bsf else int(args.k)

    for rec in history_records:
        rec["hidden_dim"] = hidden_dim_model
        rec["n_concepts"] = n_concepts
        rec["active_scalars_per_sample"] = active_scalars

    if results_dir:
        hist_fname = "sae_training_history_quicktest.csv" if getattr(args, "quick_test", False) else "sae_training_history.csv"
        history_csv = os.path.join(results_dir, hist_fname)
        save_records_to_csv(history_csv, history_records)

        # Write summary row for this model to CSV
        if history_records:
            last_rec = history_records[-1]
            best_r2 = max(r["r2_score_val"] for r in history_records)
            best_l2 = min(r["avg_l2_loss_val"] for r in history_records)
            if n_concepts > 0 and (last_rec["dead_codes_val"] / float(n_concepts)) > 0.50:
                print(
                    f"[WARNING] {name}: high dead-code rate "
                    f"({last_rec['dead_codes_val']:.0f}/{n_concepts} = "
                    f"{100.0 * last_rec['dead_codes_val'] / n_concepts:.1f}% > 50%)."
                )
            summary_record = [{
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_name": name,
                "total_epochs": args.epochs,
                "k": args.k,
                "expansion_factor": eff_exp,
                "hidden_dim": hidden_dim_model,
                "n_concepts": n_concepts,
                "active_scalars_per_sample": active_scalars,
                "block_size": block_sz,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "final_train_loss": last_rec["train_loss"],
                "final_r2_val": last_rec["r2_score_val"],
                "best_r2_val": best_r2,
                "final_avg_l2_val": last_rec["avg_l2_loss_val"],
                "best_avg_l2_val": best_l2,
                "final_relative_l2_val": last_rec["relative_avg_l2_loss_val"],
                "final_sparsity_val": last_rec["sparsity_eps_val"],
                "final_dead_codes_val": last_rec["dead_codes_val"],
                "final_hoyer_val": last_rec["hoyer_val"],
                "final_collinearity_val": last_rec["dictionary_collinearity_val"],
            }]
            summ_fname = "sae_summary_quicktest.csv" if getattr(args, "quick_test", False) else "sae_summary.csv"
            summary_csv = os.path.join(results_dir, summ_fname)
            save_records_to_csv(summary_csv, summary_record)

    return model

def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main(args):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    target_layer = getattr(args, "target_layer", "fpn")
    if target_layer == "box_head":
        cache_dir = "./interpretability_analysis/features_box_head"
        checkpoint_dir = args.checkpoint_dir if getattr(args, "checkpoint_dir", "") else "./interpretability_analysis/checkpoints_box_head"
        if args.results_dir == "./interpretability_analysis/results":
            args.results_dir = "./interpretability_analysis/results_box_head"
    else:
        cache_dir = "./interpretability_analysis/features"
        checkpoint_dir = args.checkpoint_dir if getattr(args, "checkpoint_dir", "") else "./interpretability_analysis/checkpoints"

    if args.quick_test and not getattr(args, "checkpoint_dir", ""):
        checkpoint_dir = checkpoint_dir + "_quicktest"

    # Results directory setup and overwrite logic
    if args.results_dir:
        os.makedirs(args.results_dir, exist_ok=True)
        if not args.quick_test and not args.compare_only and (args.overwrite_results or "all" in args.models):
            for fname in ["sae_summary.csv", "sae_training_history.csv", "sae_dictionary_comparisons.csv"]:
                p = os.path.join(args.results_dir, fname)
                if os.path.exists(p):
                    try:
                        os.remove(p)
                        print(f"[CLEANUP] Removed existing results file: {p}")
                    except Exception as e:
                        print(f"Warning: Could not remove {p}: {e}")
        elif not args.quick_test and args.compare_only and args.overwrite_results:
            p = os.path.join(args.results_dir, "sae_dictionary_comparisons.csv")
            if os.path.exists(p):
                try:
                    os.remove(p)
                    print(f"[CLEANUP] Removed existing dictionary comparison file: {p}")
                except Exception as e:
                    print(f"Warning: Could not remove {p}: {e}")

    if args.logger == "wandb":
        import wandb
        logger = wandb.init(project="sam3-sae-interpretability", config=vars(args))
    elif args.logger == "tensorboard":
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(log_dir="./runs/sae_interpretability")
    else:
        logger = None

    train_cache = os.path.join(cache_dir, "train_features_quicktest.pt" if args.quick_test else "train_features.pt")
    val_cache = os.path.join(cache_dir, "val_features_quicktest.pt" if args.quick_test else "val_features.pt")
    full_train_cache = os.path.join(cache_dir, "train_features.pt")
    full_val_cache = os.path.join(cache_dir, "val_features.pt")

    # If features are already cached, load them directly without loading SAM3
    if os.path.exists(full_train_cache) and os.path.exists(full_val_cache):
        print(f"Found cached features at {cache_dir}. Loading directly...")
        train_features = torch.load(full_train_cache, weights_only=False)
        val_features = torch.load(full_val_cache, weights_only=False)
    elif os.path.exists(train_cache) and os.path.exists(val_cache):
        print(f"Found quicktest cached features at {cache_dir}. Loading directly...")
        train_features = torch.load(train_cache, weights_only=False)
        val_features = torch.load(val_cache, weights_only=False)
    else:
        # Load Model only if feature extraction is required
        print("Cached features not found. Initializing SAM3 Faster R-CNN for feature extraction...")
        model = build_sam3_fasterrcnn(trainable_backbone=False)
        
        # Load weights
        if args.weight_checkpoint and os.path.exists(args.weight_checkpoint):
            print(f"Found weights: {args.weight_checkpoint}. Loading...")
            state_dict = torch.load(args.weight_checkpoint, map_location="cpu", weights_only=False)
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            model.load_state_dict(state_dict, strict=False)
        else:
            print(f"Warning: No weights found at {args.weight_checkpoint}. Using initialized weights.")

        model.to(device)
        model.eval()

        # Resolve dataset image path
        candidate_dirs = [
            args.base_image_dir,
            os.path.join(args.dataset_path, "images/images") if args.dataset_path else None,
            os.path.join(args.dataset_path, "images") if args.dataset_path else None,
            "/local_data/RIVA/images/images",
            "/local_data/RIVA/images",
            "./RIVA/images/images",
            "./data/RIVA/images/images",
            "./images/images"
        ]

        resolved_base_dir = None
        train_paths, val_paths, test_paths = [], [], []

        for candidate in candidate_dirs:
            if candidate and os.path.isdir(candidate):
                tr, va, te = get_data_splits(candidate)
                if len(tr) > 0 or len(va) > 0:
                    resolved_base_dir = candidate
                    train_paths, val_paths, test_paths = tr, va, te
                    break

        if not resolved_base_dir:
            raise FileNotFoundError(
                "Could not find dataset images in any of the default locations. "
                "Please specify the directory containing 'train', 'val', 'test' folders via: "
                "--base_image_dir <path> (e.g. --base_image_dir /local_data/RIVA/images/images)"
            )

        print(f"Using dataset from: {resolved_base_dir}")
        if args.quick_test:
            train_paths = train_paths[:3]
            val_paths = val_paths[:2]
        print(f"Data Splits -> Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")

        train_features = extract_and_cache_features(model, train_paths, train_cache, device, target_layer=target_layer, fpn_level=args.fpn_level)
        val_features = extract_and_cache_features(model, val_paths, val_cache, device, target_layer=target_layer, fpn_level=args.fpn_level)
    # Test set extraction can be done later if needed for final eval
    # test_features = extract_and_cache_features(model, test_paths, os.path.join(cache_dir, "test_features.pt"), device)

    input_dim = train_features.shape[1]
    eff_1d_exp = args.sae_1d_expansion_factor if args.sae_1d_expansion_factor is not None else args.expansion_factor
    hidden_dim_1d = int(input_dim * eff_1d_exp)
    hidden_dim_bsf = int(input_dim * args.expansion_factor)
    n_groups = max(1, hidden_dim_bsf // args.block_size)
    eff_ratopk_delta = args.ratopk_delta if args.ratopk_delta is not None else (1.0 if target_layer == "box_head" else 0.5)
    print(
        f"Input Dim: {input_dim} | 1D Hidden Dim: {hidden_dim_1d} (exp={eff_1d_exp}, k={args.k}) | "
        f"BSF Hidden Dim: {hidden_dim_bsf} ({n_groups} groups x {args.block_size}D, l0={args.k}) | "
        f"RATopK delta={eff_ratopk_delta}, use_multiplier={args.ratopk_use_multiplier}"
    )

    os.makedirs(checkpoint_dir, exist_ok=True)

    def _sample_ratopk_points():
        norms = train_features.norm(dim=-1)
        q30 = torch.quantile(norms[:100000].float(), 0.30)
        valid_idx = torch.where(norms > q30)[0]
        if len(valid_idx) == 0:
            valid_idx = torch.arange(len(train_features))
        g = torch.Generator().manual_seed(42)
        n_pts = min(1024, len(valid_idx))
        perm = valid_idx[torch.randperm(len(valid_idx), generator=g)[:n_pts]]
        return torch.nn.functional.normalize(train_features[perm].clone().float(), p=2, dim=-1)

    points_path = os.path.join(checkpoint_dir, "ratopk_points.pt")
    if os.path.exists(points_path):
        init_points = torch.load(points_path, map_location=device, weights_only=False)
        if init_points.shape[1] != input_dim:
            print(f"[INFO] Existing ratopk_points.pt dim ({init_points.shape[1]}) != input_dim ({input_dim}). Re-sampling...")
            init_points = _sample_ratopk_points()
            torch.save(init_points.cpu(), points_path)
        else:
            mean_norm = init_points.norm(dim=-1).mean().item()
            if abs(mean_norm - 1.0) > 0.05:
                print(f"[INFO] Loaded ratopk_points.pt mean norm is {mean_norm:.4f} (!= 1.0). Normalizing and re-saving...")
                init_points = torch.nn.functional.normalize(init_points.float(), p=2, dim=-1)
                torch.save(init_points.cpu(), points_path)
    else:
        init_points = _sample_ratopk_points()
        torch.save(init_points.cpu(), points_path)

    available_models = [
        "TopKSAE",
        "RATopKSAE",
        "MPSAE",
        "OMPSAE",
        "VanillaBSF",
        "GrassmannianBSF"
    ]

    def build_model(model_name, hidden_override=None, n_groups_override=None, points_override=None, use_multiplier_override=None):
        dev_str = str(device)
        h_1d = hidden_override if hidden_override is not None else hidden_dim_1d
        ng_bsf = n_groups_override if n_groups_override is not None else n_groups
        pts = points_override if points_override is not None else init_points
        use_mult = use_multiplier_override if use_multiplier_override is not None else args.ratopk_use_multiplier
        if model_name == "TopKSAE":
            return TopKSAE(input_dim, h_1d, top_k=args.k, device=dev_str)
        elif model_name == "RATopKSAE":
            return RATopKSAE(
                input_dim,
                h_1d,
                points=pts.to(device),
                top_k=args.k,
                delta=eff_ratopk_delta,
                use_multiplier=use_mult,
                device=dev_str,
            )
        elif model_name == "MPSAE":
            return MPSAE(input_dim, h_1d, k=args.k, device=dev_str)
        elif model_name == "OMPSAE":
            return OMPSAE(input_dim, h_1d, k=args.k, device=dev_str)
        elif model_name == "VanillaBSF":
            return VanillaBSF(d=input_dim, n_groups=ng_bsf, group_size=args.block_size, l0=args.k).to(device)
        elif model_name == "GrassmannianBSF":
            return GrassmannianBSF(d=input_dim, n_groups=ng_bsf, group_size=args.block_size, l0=args.k).to(device)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

    def _get_dict(m):
        if hasattr(m, 'get_dictionary') and callable(m.get_dictionary):
            return m.get_dictionary()
        elif hasattr(m, 'dictionary'):
            return m.dictionary
        return None

    # Handle --quick_test mode
    if args.quick_test:
        print("\n*** [QUICK TEST MODE ENABLED] ***")
        print("Trimming dataset to 1000 samples and epochs to 2 for rapid pipeline verification.")
        args.epochs = 2
        train_features = train_features[:1000]
        val_features = val_features[:500]
    elif args.max_samples and args.max_samples > 0:
        print(f"\nSubsetting training features to {args.max_samples:,} samples (from {len(train_features):,}).")
        train_features = train_features[:args.max_samples]

    # Determine which models to train
    if "all" in args.models:
        target_models = available_models
    else:
        target_models = [m for m in args.models if m in available_models]

    trained_models = {}

    if not args.compare_only:
        print(f"\nTarget models to train: {target_models}")
        for name in target_models:
            print(f"\nInstantiating {name}...")
            set_seed(42)
            sae = build_model(name)
            trained = train_sae(sae, name, train_features, val_features, args, device, logger, results_dir=args.results_dir)
            trained_models[name] = trained
            
            checkpoint_path = os.path.join(checkpoint_dir, f"{name}_sae.pt")
            torch.save(trained.state_dict(), checkpoint_path)
            print(f"Saved {name} to {checkpoint_path}")
            
            if args.logger == "wandb":
                artifact = wandb.Artifact(name=f"{name}_sae", type="model")
                artifact.add_file(checkpoint_path)
                wandb.log_artifact(artifact)
    else:
        print("\n--compare_only enabled: Skipping training, proceeding directly to dictionary comparison.")

    if getattr(args, "skip_compare", False) and not args.compare_only:
        print("\n--skip_compare enabled: Skipping final dictionary comparison.")
        if args.logger == "wandb":
            wandb.finish()
        return

    # Dictionary comparison (gather in-memory models + existing saved checkpoints)
    print("\n--- Final Dictionary Comparison ---")
    all_dictionaries = {}

    # 1. From models just trained in this run
    for name, m in trained_models.items():
        d = _get_dict(m)
        if d is not None:
            all_dictionaries[name] = d.detach().cpu()

    # 2. From saved checkpoints on disk for models not trained in this run
    for name in available_models:
        if name not in all_dictionaries:
            ckpt_path = os.path.join(checkpoint_dir, f"{name}_sae.pt")
            if os.path.exists(ckpt_path):
                print(f"Loading existing checkpoint for comparison: {name} ({ckpt_path})")
                try:
                    set_seed(42)
                    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    inferred_h, inferred_ng = infer_sae_dims_from_state_dict(
                        name, st, input_dim=input_dim, block_size=args.block_size,
                        default_expansion_factor=eff_1d_exp if "BSF" not in name else args.expansion_factor
                    )
                    pts_load = infer_ratopk_points_from_state_dict(st, init_points) if name == "RATopKSAE" else None
                    use_mult_load = bool("dictionary.multiplier" in st) if name == "RATopKSAE" else None
                    m = build_model(
                        name,
                        hidden_override=inferred_h,
                        n_groups_override=inferred_ng,
                        points_override=pts_load,
                        use_multiplier_override=use_mult_load,
                    )
                    m.load_state_dict(st, strict=False)
                    d = _get_dict(m)
                    if d is not None:
                        all_dictionaries[name] = d.detach().cpu()
                except Exception as e:
                    print(f"Warning: Could not load {name} for comparison: {e}")

    names = list(all_dictionaries.keys())
    print(f"Available dictionaries for comparison: {names}")
    
    comparison_records = []
    max_hungarian_atoms = int(getattr(args, "max_hungarian_atoms", 4096))
    if len(names) < 2:
        print("Note: Less than 2 models available for pairwise comparison.")
    else:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                n1, n2 = names[i], names[j]
                d1, d2 = all_dictionaries[n1], all_dictionaries[n2]
                
                # Check dimensions before Hungarian loss
                if d1.shape == d2.shape:
                    try:
                        d1_norm = torch.nn.functional.normalize(d1.float().to(device), p=2, dim=-1)
                        d2_norm = torch.nn.functional.normalize(d2.float().to(device), p=2, dim=-1)
                        num_atoms_int = int(d1_norm.shape[0])
                        num_atoms = float(num_atoms_int)

                        # Chunked mean max absolute cosine similarity (VRAM-safe even for 16,384 atoms)
                        max_sims = []
                        chunk_sz = 1024
                        with torch.no_grad():
                            for s_idx in range(0, num_atoms_int, chunk_sz):
                                cos_blk = torch.matmul(d1_norm[s_idx:s_idx + chunk_sz], d2_norm.T)
                                max_sims.append(cos_blk.abs().max(dim=1).values)
                        mean_max_cos_sim = float(torch.cat(max_sims, dim=0).mean().item())

                        if num_atoms_int <= max_hungarian_atoms:
                            # overcomplete hungarian_loss and cosine_hungarian_loss return sum over matched rows
                            h_loss_raw = hungarian_loss(d1_norm, d2_norm)
                            ch_loss_raw = cosine_hungarian_loss(d1_norm, d2_norm)
                            h_loss = float(h_loss_raw) / num_atoms
                            ch_loss = float(ch_loss_raw) / num_atoms
                            matched_cos_sim = 1.0 - ch_loss
                        else:
                            print(
                                f"  [INFO] {n1} vs {n2}: num_atoms={num_atoms_int} > max_hungarian_atoms={max_hungarian_atoms}; "
                                "skipping O(N^3) Hungarian assignment and recording chunked mean_max_cos_sim only."
                            )
                            h_loss = float("nan")
                            ch_loss = float("nan")
                            matched_cos_sim = float("nan")

                        print(f"Comparison {n1} vs {n2}:")
                        print(f"  Mean Euclidean Hungarian Loss: {h_loss:.4f}")
                        print(f"  Mean Cosine Hungarian Loss:    {ch_loss:.4f}")
                        print(f"  Matched Cosine Similarity:     {matched_cos_sim:.4f}")
                        print(f"  Mean Max Cosine Similarity:    {mean_max_cos_sim:.4f}")

                        comparison_records.append({
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "model_1": n1,
                            "model_2": n2,
                            "hungarian_loss": round(float(h_loss), 6) if not math.isnan(h_loss) else "",
                            "cosine_hungarian_loss": round(float(ch_loss), 6) if not math.isnan(ch_loss) else "",
                            "matched_cosine_similarity": round(float(matched_cos_sim), 6) if not math.isnan(matched_cos_sim) else "",
                            "mean_max_cosine_sim": round(float(mean_max_cos_sim), 6),
                        })

                        if logger:
                            comp_name = f"{n1}_vs_{n2}"
                            metrics = {f"Comparison/{comp_name}_mean_max_cosine_sim": mean_max_cos_sim}
                            if not math.isnan(h_loss):
                                metrics[f"Comparison/{comp_name}_hungarian_loss"] = h_loss
                                metrics[f"Comparison/{comp_name}_cosine_hungarian_loss"] = ch_loss
                                metrics[f"Comparison/{comp_name}_matched_cosine_similarity"] = matched_cos_sim
                            if args.logger == "wandb":
                                logger.log(metrics)
                            elif args.logger == "tensorboard":
                                for mk, mv in metrics.items():
                                    logger.add_scalar(mk, mv, 0)
                    except Exception as e:
                        print(f"Comparison {n1} vs {n2} skipped due to error: {e}")
                else:
                    print(f"Comparison {n1} ({d1.shape}) vs {n2} ({d2.shape}): Shapes differ, skipping Hungarian loss.")

    if comparison_records and args.results_dir:
        comp_fname = "sae_dictionary_comparisons_quicktest.csv" if getattr(args, "quick_test", False) else "sae_dictionary_comparisons.csv"
        comp_csv = os.path.join(args.results_dir, comp_fname)
        save_records_to_csv(comp_csv, comparison_records)

    if args.logger == "wandb":
        wandb.finish()

if __name__ == "__main__":
    available_choices = ["all", "TopKSAE", "RATopKSAE", "MPSAE", "OMPSAE", "VanillaBSF", "GrassmannianBSF"]
    parser = argparse.ArgumentParser(description="Train SAEs and BSFs on SAM3 Faster R-CNN features")
    parser.add_argument("--target_layer", type=str, default="fpn", choices=["fpn", "box_head"],
                        help="Target architecture layer for SAE interpretability (default: 'fpn').")
    parser.add_argument("--models", nargs="+", default=["all"], choices=available_choices,
                        help="List of SAE/BSF models to train. (default: all)")
    parser.add_argument("--quick_test", action="store_true",
                        help="Fast test mode: trains for 2 epochs on 1000 samples to verify pipeline.")
    parser.add_argument("--overwrite_results", action="store_true", default=False,
                        help="Overwrite existing results CSV files instead of appending.")
    parser.add_argument("--compare_only", action="store_true",
                        help="Skip training and run dictionary comparison on existing checkpoints.")
    parser.add_argument("--skip_compare", action="store_true",
                        help="Skip pairwise dictionary comparison at the end of training.")
    parser.add_argument("--max_hungarian_atoms", type=int, default=4096,
                        help="Skip O(N^3) Hungarian assignment when dictionary size exceeds this limit (default: 4096).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=4096, help="Batch size (default: 4096 for 1D feature vectors)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")
    parser.add_argument("--max_samples", type=int, default=0, help="Optional cap on training activations (e.g. 500000). 0 = all.")
    parser.add_argument("--k", type=int, default=16, help="Target sparsity (L0 / k)")
    parser.add_argument("--expansion_factor", type=float, default=4.0, help="Expansion factor for dictionary size (BSFs, and fallback for 1D SAEs)")
    parser.add_argument("--sae_1d_expansion_factor", type=float, default=None,
                        help="Optional separate expansion factor for 1D SAEs (e.g. 16.0 to match BSF capacity at fixed L0)")
    parser.add_argument("--ratopk_delta", type=float, default=None,
                        help="Relaxation delta for RATopKSAE (defaults to 1.0 for box_head, 0.5 for fpn)")
    parser.add_argument("--ratopk_use_multiplier", action="store_true", default=False,
                        help="Enable learnable ball-radius multiplier in RATopKSAE")
    parser.add_argument("--fpn_level", type=str, default="0", choices=["0", "1", "2", "3"],
                        help="Target FPN level when --target_layer fpn (default: '0')")
    parser.add_argument("--block_size", type=int, default=4, help="Block size for Block-Sparse Featurizers (BSF)")
    parser.add_argument("--logger", type=str, choices=["wandb", "tensorboard", "none"], default="wandb", help="Logger to use")
    parser.add_argument("--results_dir", type=str, default="./interpretability_analysis/results",
                        help="Directory to save CSV logs and summaries")
    parser.add_argument("--checkpoint_dir", type=str, default="",
                        help="Optional override directory for saving/loading SAE checkpoints")
    parser.add_argument("--base_image_dir", type=str, default="",
                        help="Path to folder containing 'train', 'val', 'test' image folders")
    parser.add_argument("--dataset_path", type=str, default="",
                        help="Root path to the RIVA dataset (e.g. /local_data/RIVA)")
    parser.add_argument("--weight_checkpoint", type=str, default="./weights/rcnn_best_anchors/best_checkpoint.pth", help="Path to weights checkpoint")
    
    args = parser.parse_args()
    main(args)
