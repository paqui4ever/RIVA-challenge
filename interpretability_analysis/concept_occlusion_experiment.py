"""
Causal Concept Occlusion Experiment
===================================
Links learned Sparse Autoencoder (SAE) and Block-Sparse Featurizer (BSF) concepts
directly to Faster R-CNN Bethesda class predictions on Ground-Truth annotated cells
via systematic causal occlusion.

Supports both:
- --target_layer fpn      (input_dim = 256, FPN Level '1' at 144x144, linear RoI token intervention)
- --target_layer box_head (input_dim = 1024, post-TwoMLPHead features, linear cls_score intervention)

Outputs:
1. Single-Concept Causal Attribution CSV (concept_occlusion_single_{sae_type}.csv)
2. Cumulative Top-M Occlusion Curves CSV (concept_occlusion_cumulative_{sae_type}.csv)
3. Cross-Model Summary CSV (concept_occlusion_summary_all_models.csv)
4. Three Publication-Quality Visualizations:
   - {sae_type}_causal_attribution_heatmap.png
   - {sae_type}_cumulative_occlusion_curves.png
   - {sae_type}_qualitative_occlusion_panels.png
"""

import os
import sys
import shutil
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Set

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import torchvision.transforms.functional as TVF
from torchvision.ops import roi_align
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import TwoSlopeNorm

# Ensure project root and interpretability_analysis are in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Section A: Required Imports
from models.sam3_rcnn_v2 import build_sam3_fasterrcnn, sam3_resize_longest_side_and_pad_square
from train_saes import get_data_splits, extract_box_head_spatial_grid
from common_utils import (
    compute_concept_roi_hirescam,
    get_decoding_dictionary,
    get_ordered_logit_indices,
    normalize_for_sam3_backbone,
)

try:
    from overcomplete import TopKSAE
except ImportError:
    try:
        from overcomplete.sae.topk_sae import TopKSAE
    except ImportError:
        class TopKSAE(nn.Module):
            def __init__(self, input_dim: int, hidden_dim: int, top_k: int = 16):
                super().__init__()
                self.input_dim = input_dim
                self.hidden_dim = hidden_dim
                self.top_k = top_k
                self.encoder = nn.Linear(input_dim, hidden_dim)
                self.decoder = nn.Linear(hidden_dim, input_dim, bias=False)

            def forward(self, x: torch.Tensor):
                pre = self.encoder(x)
                topk_vals, topk_idx = torch.topk(torch.relu(pre), min(self.top_k, pre.shape[-1]), dim=-1)
                z = torch.zeros_like(pre).scatter_(-1, topk_idx, topk_vals)
                x_hat = self.decoder(z)
                return None, z, x_hat

            def get_dictionary(self) -> torch.Tensor:
                return self.decoder.weight.t()

from custom_saes import (
    RATopKSAE,
    OMPSAE,
    MpSAE as MPSAE,
    BSF,
    VanillaBSF,
    GrassmannianBSF,
)
from bethesda_concept_attribution import (
    find_annotations_files,
    load_all_annotations,
    find_image_directory,
    AnnotatedImageDataset,
    load_sam3_rcnn,
    build_and_load_sae,
    PRIMARY_CLINICAL_CLASSES,
    BETHESDA_COLORS,
    CLASS_ID_TO_CANONICAL,
)

HIGH_GRADE_SET = {"HSIL", "SCC", "ASC-H"}
LOW_GRADE_SET = {"LSIL", "ASC-US"}
NORMAL_SET = {"NILM"}

OCCLUSION_BUDGETS = [0, 1, 2, 3, 5, 8, 12, 16, 24, 32]


# ==============================================================================
# Section B: Exact Faster R-CNN Class-to-Logit Index Mapping
# ==============================================================================

def build_class_logit_mappings(
    annotations_df: Optional[pd.DataFrame] = None
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Builds class_to_logit_idx and logit_idx_to_class mappings.
    In data/dataset.py: class_id = int(row['class']) + 1 (0 = background, 1..8 = Bethesda classes).
    Fallback uses CLASS_ID_TO_CANONICAL so that every canonical class in
    PRIMARY_CLINICAL_CLASSES maps to its exact logit index in 1..8 of cls_score ([N, 9]).
    """
    class_to_logit_idx: Dict[str, int] = {v: k + 1 for k, v in CLASS_ID_TO_CANONICAL.items()}

    if annotations_df is not None:
        for _, row in annotations_df.iterrows():
            canonical_name = row.get("canonical_class")
            orig_class = row.get("orig_class", row.get("class", None))
            if pd.notna(canonical_name) and pd.notna(orig_class):
                try:
                    c_int = int(orig_class)
                    if 0 <= c_int <= 7:
                        class_to_logit_idx[str(canonical_name)] = c_int + 1
                except (ValueError, TypeError):
                    pass

    logit_idx_to_class: Dict[int, str] = {idx: cls_name for cls_name, idx in class_to_logit_idx.items()}
    logit_idx_to_class[0] = "BACKGROUND"

    print(f"[INFO] Built Faster R-CNN logit index mapping (1..8 foreground): {class_to_logit_idx}")
    return class_to_logit_idx, logit_idx_to_class


# ==============================================================================
# Section C: Ground-Truth Cell Feature Extraction Pipeline
# ==============================================================================

def extract_ground_truth_cell_features(
    sam3_model: nn.Module,
    dataloader: DataLoader,
    annotations_by_img: Dict[str, List[Dict[str, Any]]],
    class_to_logit_idx: Dict[str, int],
    target_layer: str,
    device: torch.device,
    fpn_level: str = "0",
) -> Dict[str, Any]:
    """
    Extracts normalized SAM3 representations on Ground-Truth annotated cells.
    - target_layer == 'box_head':
        Extracts pooled GT cell boxes -> box_head -> x_orig of shape (N_cells, 1024).
    - target_layer == 'fpn':
        Extracts FPN Level '1' (144x144) -> roi_align (11x11, spatial_scale=H_feat/1008.0) -> roi_orig of shape (N_cells, 256, 11, 11).
    Returns cached representations and metadata for all GT cells.
    """
    sam3_model.eval()

    mean_val = getattr(sam3_model.backbone, "image_mean", [0.5, 0.5, 0.5])
    std_val = getattr(sam3_model.backbone, "image_std", [0.5, 0.5, 0.5])
    mean_t = torch.tensor(mean_val, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std_val, device=device).view(1, 3, 1, 1)

    all_cell_metadata: List[Dict[str, Any]] = []
    collected_tensors: List[torch.Tensor] = []
    collected_pooled_rois: List[torch.Tensor] = []
    global_cell_idx = 0

    with torch.no_grad():
        for batch_imgs, batch_paths, batch_h, batch_w in tqdm(dataloader, desc=f"Extracting GT cell features ({target_layer})"):
            B = batch_imgs.shape[0]
            batch_dev = batch_imgs.to(device)

            # Step 1: Normalize & Run Backbone
            norm_imgs = normalize_for_sam3_backbone(sam3_model, batch_dev)
            fpn_feats = sam3_model.backbone(norm_imgs)

            # Step 2: Scale Ground-Truth Cell Boxes to 1008x1008
            batch_boxes_list: List[torch.Tensor] = []
            batch_cell_records: List[List[Dict[str, Any]]] = []

            for b in range(B):
                img_path = batch_paths[b]
                img_filename = os.path.basename(img_path)
                h_orig = int(batch_h[b])
                w_orig = int(batch_w[b])
                scale = 1008.0 / float(max(h_orig, w_orig))

                gt_cells = annotations_by_img.get(img_filename, [])
                if not gt_cells:
                    base_no_ext = os.path.splitext(img_filename)[0].lower()
                    for k, v in annotations_by_img.items():
                        if os.path.splitext(k)[0].lower() == base_no_ext:
                            gt_cells = v
                            break

                cur_img_boxes: List[List[float]] = []
                cur_img_records: List[Dict[str, Any]] = []

                for cell in gt_cells:
                    cx_orig, cy_orig = float(cell["x"]), float(cell["y"])
                    w_orig_cell = float(cell.get("width", 100.0))
                    h_orig_cell = float(cell.get("height", 100.0))
                    cls_name = str(cell["class_name"])

                    cx_pad = cx_orig * scale
                    cy_pad = cy_orig * scale
                    w_pad = w_orig_cell * scale
                    h_pad = h_orig_cell * scale

                    x1_pad = max(0.0, min(1008.0, cx_pad - w_pad / 2.0))
                    y1_pad = max(0.0, min(1008.0, cy_pad - h_pad / 2.0))
                    x2_pad = max(0.0, min(1008.0, cx_pad + w_pad / 2.0))
                    y2_pad = max(0.0, min(1008.0, cy_pad + h_pad / 2.0))

                    if x2_pad <= x1_pad + 1.0:
                        x2_pad = min(1008.0, x1_pad + 4.0)
                    if y2_pad <= y1_pad + 1.0:
                        y2_pad = min(1008.0, y1_pad + 4.0)

                    cur_img_boxes.append([x1_pad, y1_pad, x2_pad, y2_pad])
                    cur_img_records.append({
                        "cell_idx": global_cell_idx,
                        "image_path": img_path,
                        "image_filename": img_filename,
                        "class_name": cls_name,
                        "orig_class": cell.get("orig_class", -1),
                        "logit_idx": class_to_logit_idx.get(cls_name, -1),
                        "x1_pad": x1_pad,
                        "y1_pad": y1_pad,
                        "x2_pad": x2_pad,
                        "y2_pad": y2_pad,
                        "cx_pad": cx_pad,
                        "cy_pad": cy_pad,
                        "w_pad": w_pad,
                        "h_pad": h_pad,
                    })
                    global_cell_idx += 1

                if cur_img_boxes:
                    batch_boxes_list.append(torch.tensor(cur_img_boxes, dtype=torch.float32, device=device))
                else:
                    batch_boxes_list.append(torch.zeros((0, 4), dtype=torch.float32, device=device))
                batch_cell_records.append(cur_img_records)

            # Step 3: Extract Features per Target Layer
            total_b_cells = sum(len(r) for r in batch_cell_records)
            if total_b_cells == 0:
                continue

            if target_layer == "box_head":
                image_shapes = [(1008, 1008) for _ in range(B)]
                pooled = sam3_model.roi_heads.box_roi_pool(fpn_feats, batch_boxes_list, image_shapes)
                x_orig = sam3_model.roi_heads.box_head(pooled)  # (N_cells, 1024)
                collected_tensors.append(x_orig.detach().cpu())
                collected_pooled_rois.append(pooled.detach().cpu())
            else:  # target_layer == "fpn"
                feat_lvl = fpn_feats[fpn_level]  # (B, 256, H_feat, W_feat)
                H_feat = feat_lvl.shape[2]
                spatial_scale = float(H_feat) / 1008.0
                roi_orig = roi_align(
                    feat_lvl,
                    batch_boxes_list,
                    output_size=(11, 11),
                    spatial_scale=spatial_scale,
                    sampling_ratio=3
                )  # (N_cells, 256, 11, 11)
                collected_tensors.append(roi_orig.detach().cpu())

            for cur_img_records in batch_cell_records:
                all_cell_metadata.extend(cur_img_records)

    if not collected_tensors:
        raise RuntimeError("No ground-truth cells were extracted. Please verify annotations and dataset paths.")

    stacked_feats = torch.cat(collected_tensors, dim=0)
    stacked_pooled_rois = torch.cat(collected_pooled_rois, dim=0) if collected_pooled_rois else None
    print(f"[INFO] Successfully extracted {stacked_feats.shape[0]} GT cell features (shape: {tuple(stacked_feats.shape)})")

    return {
        "features": stacked_feats,
        "pooled_rois": stacked_pooled_rois,
        "metadata": all_cell_metadata,
        "num_cells": stacked_feats.shape[0],
    }


# ==============================================================================
# Occlusion Mechanics & Inference
# ==============================================================================

def _encode_sae_for_occlusion(
    sae_model: nn.Module,
    x_orig: torch.Tensor,
    is_bsf: bool,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Encodes features in chunks to avoid OOM on large 16,384-atom 1D SAEs."""
    z_act_parts = []
    z_blk_parts = []
    x_hat_parts = []
    for start in range(0, len(x_orig), chunk_size):
        xc = x_orig[start:start + chunk_size]
        if is_bsf:
            zb = sae_model.encode_blocks(xc)
            za = zb.norm(dim=-1)
            xh = sae_model.decode(zb)
            z_blk_parts.append(zb)
        else:
            _, za, xh = sae_model(xc)
        z_act_parts.append(za)
        x_hat_parts.append(xh)
    z_act = torch.cat(z_act_parts, dim=0)
    z_blk = torch.cat(z_blk_parts, dim=0) if is_bsf else None
    x_hat = torch.cat(x_hat_parts, dim=0)
    return z_act, z_blk, x_hat


def run_causal_occlusion_for_model(
    sae_model: nn.Module,
    is_bsf: bool,
    num_concepts: int,
    cached_data: Dict[str, Any],
    sam3_model: nn.Module,
    target_layer: str,
    class_to_logit_idx: Dict[str, int],
    logit_idx_to_class: Dict[int, str],
    device: torch.device
) -> Dict[str, Any]:
    """
    Prepares full SAE reconstruction and VRAM-efficient single/cumulative occlusion
    state on ground-truth cell features.

    In `box_head` mode, avoids materializing [N, C, 1024] (~100 GB at C=16,384) by
    pre-projecting the dictionary through `W_cls` ONCE:
      - 1D SAE: W_D = D_dec @ W_cls.T  [C, 9]
      - BSF:    W_atoms = einsum('cgd,kd->cgk', atoms, W_cls)  [C, 4, 9]
    and computes both zero-ablation and mean-ablation shifts in concept chunks.
    """
    sae_model.eval()
    sam3_model.eval()

    cls_score = sam3_model.roi_heads.box_predictor.cls_score
    box_head = sam3_model.roi_heads.box_head

    features_cpu = cached_data["features"]
    num_cells = cached_data["num_cells"]

    W_cls = cls_score.weight.detach().to(device)  # [9, 1024]

    if is_bsf:
        atoms = sae_model.atoms().detach().to(device)  # [num_concepts, group_size, input_dim]
        group_size = atoms.shape[1]
        D = None
    else:
        D = get_decoding_dictionary(sae_model).to(device)  # [num_concepts, input_dim]
        atoms = None
        group_size = None

    if target_layer == "box_head":
        x_orig = features_cpu.to(device)  # [N_cells, 1024]

        with torch.no_grad():
            logits_orig = cls_score(x_orig)
            probs_orig = torch.softmax(logits_orig, dim=-1)

            z_act, z_blk, x_hat_full = _encode_sae_for_occlusion(
                sae_model, x_orig, is_bsf=is_bsf, chunk_size=512
            )
            logits_full = cls_score(x_hat_full)  # [N_cells, 9]
            probs_full = torch.softmax(logits_full, dim=-1)

            if is_bsf:
                W_atoms = torch.einsum("cgd,kd->cgk", atoms, W_cls)  # [C, 4, 9]
                W_D = None
                # Mean delta_logits per concept across cells: [C, 9]
                z_blk_mean = z_blk.mean(dim=0)  # [C, 4]
                mean_delta_logits = torch.einsum("cg,cgk->ck", z_blk_mean, W_atoms)
            else:
                W_D = D @ W_cls.T  # [C, 9]
                W_atoms = None
                z_mean = z_act.mean(dim=0)  # [C]
                mean_delta_logits = z_mean.unsqueeze(-1) * W_D  # [C, 9]

            cell_max_act = z_act.detach().cpu()
            roi_spatial_activations = None

        return {
            "logits_orig": logits_orig.detach().cpu(),
            "probs_orig": probs_orig.detach().cpu(),
            "logits_full": logits_full.detach().cpu(),
            "probs_full": probs_full.detach().cpu(),
            "cell_max_act": cell_max_act,
            "roi_spatial_activations": roi_spatial_activations,
            "target_layer": target_layer,
            "is_bsf": is_bsf,
            "num_concepts": num_concepts,
            "z_act_box": z_act.detach().cpu(),
            "z_blk_box": z_blk.detach().cpu() if is_bsf else None,
            "W_D": W_D.detach().cpu() if W_D is not None else None,
            "W_atoms": W_atoms.detach().cpu() if W_atoms is not None else None,
            "mean_delta_logits": mean_delta_logits.detach().cpu(),
            "sae_model": sae_model,
            "atoms": atoms.detach().cpu() if atoms is not None else None,
            "D": D.detach().cpu() if D is not None else None,
            "roi_hat_full": None,
            "z_roi": None,
            "z_blk_roi": None,
            "mean_roi_contrib": None,
            "logits_minus_c_zero": None,
            "logits_minus_c_mean": None,
        }

    else:  # target_layer == "fpn"
        roi_orig = features_cpu.to(device)  # [N_cells, 256, 11, 11]

        with torch.no_grad():
            logits_orig = cls_score(box_head(roi_orig))  # [N_cells, 9]
            probs_orig = torch.softmax(logits_orig, dim=-1)

            roi_tokens = roi_orig.permute(0, 2, 3, 1).contiguous().view(num_cells * 121, 256)
            z_act_flat, z_blk_flat, x_hat_flat = _encode_sae_for_occlusion(
                sae_model, roi_tokens, is_bsf=is_bsf, chunk_size=2048
            )

            z_roi = z_act_flat.view(num_cells, 121, num_concepts)
            z_blk_roi = z_blk_flat.view(num_cells, 121, num_concepts, group_size) if is_bsf else None
            roi_hat_full = x_hat_flat.view(num_cells, 121, 256)

            roi_hat_spatial = roi_hat_full.view(num_cells, 11, 11, 256).permute(0, 3, 1, 2).contiguous()
            logits_full = cls_score(box_head(roi_hat_spatial))  # [N_cells, 9]
            probs_full = torch.softmax(logits_full, dim=-1)

            cell_max_act = z_roi.max(dim=1).values.detach().cpu()  # [N_cells, num_concepts]
            roi_spatial_activations = z_roi.detach().cpu()         # [N_cells, 121, num_concepts]

            # Mean spatial contribution per concept [C, 121, 256] for mean-ablation
            if is_bsf:
                mean_blk = z_blk_roi.mean(dim=0)  # [121, C, 4]
                mean_roi_contrib = torch.einsum("pcg,cgd->cpd", mean_blk, atoms)  # [C, 121, 256]
            else:
                mean_z = z_roi.mean(dim=0)  # [121, C]
                mean_roi_contrib = mean_z.t().unsqueeze(-1) * D.unsqueeze(1)  # [C, 121, 256]

            # Batched single-concept occlusion for active pairs (both zero and mean ablation)
            logits_minus_c_zero = logits_full.unsqueeze(1).repeat(1, num_concepts, 1)
            logits_minus_c_mean = logits_full.unsqueeze(1).repeat(1, num_concepts, 1)

            active_mask = (cell_max_act > 1e-6)
            active_cell_indices, active_concept_indices = torch.where(active_mask)
            total_active = len(active_cell_indices)
            print(f"[INFO] Computing {total_active} active concept occlusions across {num_cells} cells (fpn)...")

            interv_batch_size = 256
            for start_idx in range(0, total_active, interv_batch_size):
                end_idx = min(start_idx + interv_batch_size, total_active)
                batch_cells = active_cell_indices[start_idx:end_idx]
                batch_concepts = active_concept_indices[start_idx:end_idx]

                interv_zero = []
                interv_mean = []
                for i_c, c_id in zip(batch_cells, batch_concepts):
                    cell_i = int(i_c.item())
                    concept_c = int(c_id.item())
                    if is_bsf:
                        contrib_c = z_blk_roi[cell_i, :, concept_c, :] @ atoms[concept_c]
                    else:
                        contrib_c = z_roi[cell_i, :, concept_c:concept_c + 1] * D[concept_c:concept_c + 1, :]
                    roi_z = (roi_hat_full[cell_i] - contrib_c).view(11, 11, 256).permute(2, 0, 1)
                    roi_m = (roi_hat_full[cell_i] - contrib_c + mean_roi_contrib[concept_c]).view(11, 11, 256).permute(2, 0, 1)
                    interv_zero.append(roi_z)
                    interv_mean.append(roi_m)

                out_zero = cls_score(box_head(torch.stack(interv_zero, dim=0)))
                out_mean = cls_score(box_head(torch.stack(interv_mean, dim=0)))
                for k_i, (i_c, c_id) in enumerate(zip(batch_cells, batch_concepts)):
                    logits_minus_c_zero[int(i_c.item()), int(c_id.item())] = out_zero[k_i]
                    logits_minus_c_mean[int(i_c.item()), int(c_id.item())] = out_mean[k_i]

        return {
            "logits_orig": logits_orig.detach().cpu(),
            "probs_orig": probs_orig.detach().cpu(),
            "logits_full": logits_full.detach().cpu(),
            "probs_full": probs_full.detach().cpu(),
            "cell_max_act": cell_max_act,
            "roi_spatial_activations": roi_spatial_activations,
            "target_layer": target_layer,
            "is_bsf": is_bsf,
            "num_concepts": num_concepts,
            "z_act_box": None,
            "z_blk_box": None,
            "W_D": None,
            "W_atoms": None,
            "mean_delta_logits": None,
            "sae_model": sae_model,
            "atoms": atoms.detach().cpu() if atoms is not None else None,
            "D": D.detach().cpu() if D is not None else None,
            "roi_hat_full": roi_hat_full.detach().cpu(),
            "z_roi": z_roi.detach().cpu(),
            "z_blk_roi": z_blk_roi.detach().cpu() if is_bsf else None,
            "mean_roi_contrib": mean_roi_contrib.detach().cpu(),
            "logits_minus_c_zero": logits_minus_c_zero.detach().cpu(),
            "logits_minus_c_mean": logits_minus_c_mean.detach().cpu(),
        }


def _get_box_head_delta_chunk(
    occ_res: Dict[str, Any],
    c_start: int,
    c_end: int,
    ablation_mode: str,
    device: torch.device,
) -> torch.Tensor:
    """Computes delta_logits [N_cells, chunk_C, 9] on `device` without materializing full [N, C, 9]."""
    if occ_res["is_bsf"]:
        z_blk = occ_res["z_blk_box"][:, c_start:c_end, :].to(device)
        w_atoms = occ_res["W_atoms"][c_start:c_end].to(device)
        delta = torch.einsum("ncg,cgk->nck", z_blk, w_atoms)
    else:
        z_act = occ_res["z_act_box"][:, c_start:c_end].to(device)
        w_d = occ_res["W_D"][c_start:c_end].to(device)
        delta = z_act.unsqueeze(-1) * w_d.unsqueeze(0)

    if ablation_mode == "mean":
        delta = delta - occ_res["mean_delta_logits"][c_start:c_end].to(device).unsqueeze(0)
    return delta


def _get_single_concept_logits_minus_c(
    occ_res: Dict[str, Any],
    cid: int,
    ablation_mode: str,
    device: torch.device,
) -> torch.Tensor:
    """Returns [N_cells, 9] logits after occluding concept `cid` under `ablation_mode`."""
    if occ_res["target_layer"] == "box_head":
        logits_full = occ_res["logits_full"].to(device)
        delta = _get_box_head_delta_chunk(occ_res, cid, cid + 1, ablation_mode, device)[:, 0, :]
        return (logits_full - delta).detach().cpu()
    key = "logits_minus_c_mean" if ablation_mode == "mean" else "logits_minus_c_zero"
    return occ_res[key][:, cid, :].detach().cpu()


# ==============================================================================
# Section D: Experiment 1 - Single-Concept Causal Attribution
# ==============================================================================

def compute_single_concept_causal_attribution(
    occ_res: Dict[str, Any],
    metadata: List[Dict[str, Any]],
    num_concepts: int,
    class_to_logit_idx: Dict[str, int],
    logit_idx_to_class: Dict[int, str],
    ablation_mode: str = "zero",
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    Computes delta_logit, contrastive delta_margin, delta_prob (9-way & 8-way fg),
    and flip rates per concept across all GT cells in memory-bounded concept chunks.
    """
    if device is None:
        device = torch.device("cpu")

    logits_full = occ_res["logits_full"].detach().to(device)  # [N, 9]
    probs_full = torch.softmax(logits_full, dim=-1)
    ordered_fg_idx = get_ordered_logit_indices(PRIMARY_CLINICAL_CLASSES, class_to_logit_idx)
    fg_idx_t = torch.tensor(ordered_fg_idx, dtype=torch.long, device=device)
    fg_probs_full = torch.softmax(logits_full[:, fg_idx_t], dim=-1)  # [N, 8]
    fg_class_pos = {cls_n: pos for pos, cls_n in enumerate(PRIMARY_CLINICAL_CLASSES)}

    cell_max_act = occ_res["cell_max_act"]
    cell_classes = [r["class_name"] for r in metadata]
    pred_full = logits_full[:, 1:9].argmax(dim=-1) + 1  # [N] in 1..8

    class_cell_indices: Dict[str, torch.Tensor] = {}
    for cls_name in PRIMARY_CLINICAL_CLASSES:
        idxs = [i for i, c in enumerate(cell_classes) if c == cls_name]
        class_cell_indices[cls_name] = torch.tensor(idxs, dtype=torch.long, device=device)

    grouped_indices: Dict[str, List[int]] = {
        "NORMAL": [i for i, c in enumerate(cell_classes) if c in NORMAL_SET],
        "LOW_GRADE": [i for i, c in enumerate(cell_classes) if c in LOW_GRADE_SET],
        "HIGH_GRADE": [i for i, c in enumerate(cell_classes) if c in HIGH_GRADE_SET],
    }

    cls_to_other_fg = {
        cls_name: [k for k in ordered_fg_idx if k != class_to_logit_idx[cls_name]]
        for cls_name in PRIMARY_CLINICAL_CLASSES
    }

    rows: List[Dict[str, Any]] = []
    chunk_size = 256 if occ_res["target_layer"] == "box_head" else num_concepts

    for c_start in range(0, num_concepts, chunk_size):
        c_end = min(c_start + chunk_size, num_concepts)
        chunk_c = c_end - c_start

        if occ_res["target_layer"] == "box_head":
            delta_chunk = _get_box_head_delta_chunk(occ_res, c_start, c_end, ablation_mode, device)
            logits_minus_chunk = logits_full.unsqueeze(1) - delta_chunk  # [N, chunk_c, 9]
        else:
            key = "logits_minus_c_mean" if ablation_mode == "mean" else "logits_minus_c_zero"
            logits_minus_chunk = occ_res[key][:, c_start:c_end, :].to(device)

        probs_minus_chunk = torch.softmax(logits_minus_chunk, dim=-1)
        fg_probs_minus_chunk = torch.softmax(logits_minus_chunk[:, :, fg_idx_t], dim=-1)
        pred_minus_chunk = logits_minus_chunk[:, :, 1:9].argmax(dim=-1) + 1  # [N, chunk_c]

        # Precompute per-class stats vectorized over chunk_c
        cls_stats: Dict[str, Dict[str, np.ndarray]] = {}
        for cls_name in PRIMARY_CLINICAL_CLASSES:
            idx_t = class_cell_indices[cls_name]
            y_idx = class_to_logit_idx[cls_name]
            p_pos = fg_class_pos[cls_name]
            other_fg = cls_to_other_fg[cls_name]

            if len(idx_t) == 0:
                cls_stats[cls_name] = {
                    "logit_drop": np.zeros(chunk_c),
                    "margin_drop": np.zeros(chunk_c),
                    "prob_drop": np.zeros(chunk_c),
                    "fg_prob_drop": np.zeros(chunk_c),
                    "active_prob_drop": np.zeros(chunk_c),
                    "flip_rate": np.full(chunk_c, np.nan),
                }
                continue

            dl = logits_full[idx_t, y_idx].unsqueeze(1) - logits_minus_chunk[idx_t, :, y_idx]  # [n_c, chunk_c]
            dl_other = (
                logits_full[idx_t][:, other_fg].mean(dim=-1, keepdim=True)
                - logits_minus_chunk[idx_t][:, :, other_fg].mean(dim=-1)
            )
            dm = dl - dl_other
            dp = probs_full[idx_t, y_idx].unsqueeze(1) - probs_minus_chunk[idx_t, :, y_idx]
            dfgp = fg_probs_full[idx_t, p_pos].unsqueeze(1) - fg_probs_minus_chunk[idx_t, :, p_pos]

            act_m = (cell_max_act[idx_t.cpu(), c_start:c_end] > 1e-5).to(device)
            act_cnt = act_m.sum(dim=0)
            act_dp = torch.where(
                act_cnt > 0,
                (dp * act_m.float()).sum(dim=0) / act_cnt.clamp_min(1).float(),
                torch.zeros(chunk_c, device=device),
            )

            orig_pred_cls = (pred_full[idx_t] == y_idx)
            if orig_pred_cls.sum() > 0:
                flips = (pred_minus_chunk[idx_t][orig_pred_cls] != y_idx).float().mean(dim=0)
                flip_arr = flips.cpu().numpy()
            else:
                flip_arr = np.full(chunk_c, np.nan)

            cls_stats[cls_name] = {
                "logit_drop": dl.mean(dim=0).cpu().numpy(),
                "margin_drop": dm.mean(dim=0).cpu().numpy(),
                "prob_drop": dp.mean(dim=0).cpu().numpy(),
                "fg_prob_drop": dfgp.mean(dim=0).cpu().numpy(),
                "active_prob_drop": act_dp.cpu().numpy(),
                "flip_rate": flip_arr,
            }

        # Grouped stats vectorized over chunk_c
        grp_stats: Dict[str, Dict[str, np.ndarray]] = {}
        for group_name, g_set in [("NORMAL", NORMAL_SET), ("LOW_GRADE", LOW_GRADE_SET), ("HIGH_GRADE", HIGH_GRADE_SET)]:
            g_idxs = grouped_indices[group_name]
            if not g_idxs:
                grp_stats[group_name] = {
                    "logit_drop": np.zeros(chunk_c),
                    "margin_drop": np.zeros(chunk_c),
                    "prob_drop": np.zeros(chunk_c),
                    "active_prob_drop": np.zeros(chunk_c),
                    "flip_rate": np.full(chunk_c, np.nan),
                }
                continue

            g_t = torch.tensor(g_idxs, dtype=torch.long, device=device)
            g_y = torch.tensor([class_to_logit_idx[cell_classes[i]] for i in g_idxs], dtype=torch.long, device=device)
            row_arange = torch.arange(len(g_idxs), device=device)

            lf_g = logits_full[g_t, g_y].unsqueeze(1)
            lm_g = logits_minus_chunk[g_t][row_arange, :, g_y]
            dl_g = lf_g - lm_g

            # Margin drop vs other foreground classes
            all_fg_lf = logits_full[g_t][:, fg_idx_t].sum(dim=-1, keepdim=True) - lf_g
            all_fg_lm = logits_minus_chunk[g_t][:, :, fg_idx_t].sum(dim=-1) - logits_minus_chunk[g_t][row_arange, :, g_y]
            dm_g = dl_g - (all_fg_lf - all_fg_lm) / 7.0

            dp_g = probs_full[g_t, g_y].unsqueeze(1) - probs_minus_chunk[g_t][row_arange, :, g_y]
            act_g = (cell_max_act[g_t.cpu(), c_start:c_end] > 1e-5).to(device)
            act_cnt_g = act_g.sum(dim=0)
            act_dp_g = torch.where(
                act_cnt_g > 0,
                (dp_g * act_g.float()).sum(dim=0) / act_cnt_g.clamp_min(1).float(),
                torch.zeros(chunk_c, device=device),
            )

            g_logit_set = {class_to_logit_idx[cn] for cn in g_set if cn in class_to_logit_idx}
            orig_in_g = torch.tensor([int(pred_full[i].item()) in g_logit_set for i in g_idxs], dtype=torch.bool, device=device)
            if orig_in_g.sum() > 0:
                pm_g = pred_minus_chunk[g_t][orig_in_g]
                in_g_after = torch.zeros_like(pm_g, dtype=torch.bool)
                for l_id in g_logit_set:
                    in_g_after |= (pm_g == l_id)
                flip_g = (~in_g_after).float().mean(dim=0).cpu().numpy()
            else:
                flip_g = np.full(chunk_c, np.nan)

            grp_stats[group_name] = {
                "logit_drop": dl_g.mean(dim=0).cpu().numpy(),
                "margin_drop": dm_g.mean(dim=0).cpu().numpy(),
                "prob_drop": dp_g.mean(dim=0).cpu().numpy(),
                "active_prob_drop": act_dp_g.cpu().numpy(),
                "flip_rate": flip_g,
            }

        overall_flips = (pred_minus_chunk != pred_full.unsqueeze(1)).float().mean(dim=0).cpu().numpy()

        for local_c in range(chunk_c):
            cid = c_start + local_c
            row_dict: Dict[str, Any] = {
                "concept_id": cid,
                "ablation_mode": ablation_mode,
            }
            for cls_name in PRIMARY_CLINICAL_CLASSES:
                st_c = cls_stats[cls_name]
                row_dict[f"mean_logit_drop_{cls_name}"] = float(st_c["logit_drop"][local_c])
                row_dict[f"mean_margin_drop_{cls_name}"] = float(st_c["margin_drop"][local_c])
                row_dict[f"mean_prob_drop_{cls_name}"] = float(st_c["prob_drop"][local_c])
                row_dict[f"mean_fg_prob_drop_{cls_name}"] = float(st_c["fg_prob_drop"][local_c])
                row_dict[f"active_prob_drop_{cls_name}"] = float(st_c["active_prob_drop"][local_c])
                fv = st_c["flip_rate"][local_c]
                row_dict[f"flip_rate_{cls_name}"] = float(fv) if not np.isnan(fv) else np.nan

            for g_name in ("NORMAL", "LOW_GRADE", "HIGH_GRADE"):
                st_g = grp_stats[g_name]
                row_dict[f"mean_logit_drop_{g_name}"] = float(st_g["logit_drop"][local_c])
                row_dict[f"mean_margin_drop_{g_name}"] = float(st_g["margin_drop"][local_c])
                row_dict[f"mean_prob_drop_{g_name}"] = float(st_g["prob_drop"][local_c])
                row_dict[f"active_prob_drop_{g_name}"] = float(st_g["active_prob_drop"][local_c])
                fv_g = st_g["flip_rate"][local_c]
                row_dict[f"flip_rate_{g_name}"] = float(fv_g) if not np.isnan(fv_g) else np.nan

            primary_margins = [row_dict[f"mean_margin_drop_{cn}"] for cn in PRIMARY_CLINICAL_CLASSES]
            primary_logits = [row_dict[f"mean_logit_drop_{cn}"] for cn in PRIMARY_CLINICAL_CLASSES]
            primary_probs = [row_dict[f"mean_prob_drop_{cn}"] for cn in PRIMARY_CLINICAL_CLASSES]

            best_cls_idx = int(np.argmax(primary_margins))
            row_dict["top_causal_class"] = PRIMARY_CLINICAL_CLASSES[best_cls_idx]
            row_dict["max_mean_margin_drop"] = float(primary_margins[best_cls_idx])
            row_dict["max_mean_logit_drop"] = float(max(primary_logits))
            row_dict["max_mean_prob_drop"] = float(primary_probs[best_cls_idx])
            row_dict["overall_flip_rate"] = float(overall_flips[local_c])
            rows.append(row_dict)

    df_single = pd.DataFrame(rows)
    df_single = df_single.sort_values(by="max_mean_margin_drop", ascending=False).reset_index(drop=True)
    return df_single


# ==============================================================================
# Section E: Experiment 2 - Cumulative Top-M Concept Occlusion Curves
# ==============================================================================

def compute_cumulative_occlusion_curves(
    occ_res: Dict[str, Any],
    df_single: pd.DataFrame,
    metadata: List[Dict[str, Any]],
    sam3_model: nn.Module,
    class_to_logit_idx: Dict[str, int],
    device: torch.device,
    ablation_mode: str = "zero",
    rank_metric: str = "mean_margin_drop",
    seeds: List[int] = [42, 1337, 2026]
) -> pd.DataFrame:
    """
    Computes cumulative Top-M concept occlusion vs. Random-M concept occlusion baseline
    across budgets m in [0, 1, 2, 3, 5, 8, 12, 16, 24, 32] for each Bethesda class,
    tracking both 9-way and 8-way foreground-conditional probabilities, with NaN for
    zero-support retention/flip rates.
    """
    target_layer = occ_res["target_layer"]
    is_bsf = occ_res["is_bsf"]
    logits_full = occ_res["logits_full"].to(device)
    cell_max_act = occ_res["cell_max_act"]
    num_concepts = df_single.shape[0]

    cls_score = sam3_model.roi_heads.box_predictor.cls_score
    box_head = sam3_model.roi_heads.box_head

    ordered_fg_idx = get_ordered_logit_indices(PRIMARY_CLINICAL_CLASSES, class_to_logit_idx)
    fg_idx_t = torch.tensor(ordered_fg_idx, dtype=torch.long, device=device)
    fg_class_pos = {cls_n: pos for pos, cls_n in enumerate(PRIMARY_CLINICAL_CLASSES)}

    cell_classes = [r["class_name"] for r in metadata]
    pred_full = logits_full[:, 1:9].argmax(dim=-1) + 1  # [N]

    global_active_concepts = torch.where(cell_max_act.sum(dim=0) > 1e-5)[0].tolist()
    if not global_active_concepts:
        global_active_concepts = list(range(num_concepts))

    if target_layer == "box_head":
        W_D_dev = occ_res["W_D"].to(device) if occ_res["W_D"] is not None else None
        W_atoms_dev = occ_res["W_atoms"].to(device) if occ_res["W_atoms"] is not None else None
        mean_delta_dev = occ_res["mean_delta_logits"].to(device)
        z_act_box = occ_res["z_act_box"]
        z_blk_box = occ_res["z_blk_box"]
    else:
        roi_hat_full = occ_res["roi_hat_full"].to(device)
        z_roi = occ_res["z_roi"].to(device)
        z_blk_roi = occ_res["z_blk_roi"].to(device) if is_bsf else None
        atoms = occ_res["atoms"].to(device) if is_bsf else None
        D = occ_res["D"].to(device) if not is_bsf else None
        mean_roi_contrib = occ_res["mean_roi_contrib"].to(device)

    curve_rows: List[Dict[str, Any]] = []

    for cls_name in PRIMARY_CLINICAL_CLASSES:
        y_idx = class_to_logit_idx[cls_name]
        p_pos = fg_class_pos[cls_name]
        cells_for_cls = [i for i, c in enumerate(cell_classes) if c == cls_name]
        if not cells_for_cls:
            continue

        cells_t = torch.tensor(cells_for_cls, dtype=torch.long, device=device)
        orig_predicted_cls = (pred_full[cells_t] == y_idx)
        has_orig_pred = bool(orig_predicted_cls.sum().item() > 0)

        col_name = f"{rank_metric}_{cls_name}"
        if col_name not in df_single.columns:
            col_name = f"mean_logit_drop_{cls_name}"
        ranked_concepts = df_single.sort_values(by=col_name, ascending=False)["concept_id"].tolist()

        if target_layer == "box_head":
            if is_bsf:
                z_blk_cls = z_blk_box[cells_for_cls].to(device)  # [N_cls, C, 4]
            else:
                z_act_cls = z_act_box[cells_for_cls].to(device)  # [N_cls, C]

        for m in OCCLUSION_BUDGETS:
            m_eff = min(m, len(ranked_concepts))

            # A. Targeted Top-M Occlusion
            if m == 0:
                t_logits = logits_full[cells_t]
            else:
                top_m = ranked_concepts[:m_eff]
                if target_layer == "box_head":
                    top_t = torch.tensor(top_m, dtype=torch.long, device=device)
                    if is_bsf:
                        delta_m = torch.einsum("nmg,mgk->nk", z_blk_cls[:, top_t, :], W_atoms_dev[top_t])
                    else:
                        delta_m = z_act_cls[:, top_t] @ W_D_dev[top_t]
                    if ablation_mode == "mean":
                        delta_m = delta_m - mean_delta_dev[top_t].sum(dim=0, keepdim=True)
                    t_logits = logits_full[cells_t] - delta_m
                else:
                    t_rois = []
                    for idx_c in cells_for_cls:
                        if is_bsf:
                            contrib_m = sum(z_blk_roi[idx_c, :, c, :] @ atoms[c] for c in top_m)
                        else:
                            contrib_m = sum(z_roi[idx_c, :, c:c + 1] * D[c:c + 1, :] for c in top_m)
                        if ablation_mode == "mean":
                            mean_m = mean_roi_contrib[top_m].sum(dim=0)
                            roi_mod = (roi_hat_full[idx_c] - contrib_m + mean_m).view(11, 11, 256).permute(2, 0, 1)
                        else:
                            roi_mod = (roi_hat_full[idx_c] - contrib_m).view(11, 11, 256).permute(2, 0, 1)
                        t_rois.append(roi_mod)
                    with torch.no_grad():
                        t_logits = cls_score(box_head(torch.stack(t_rois, dim=0)))

            t_probs = torch.softmax(t_logits, dim=-1)
            t_fg_probs = torch.softmax(t_logits[:, fg_idx_t], dim=-1)
            t_mean_prob = float(t_probs[:, y_idx].mean().item())
            t_mean_fg_prob = float(t_fg_probs[:, p_pos].mean().item())
            t_mean_logit = float(t_logits[:, y_idx].mean().item())

            if has_orig_pred:
                still_pred = (t_logits[:, 1:9].argmax(dim=-1) + 1 == y_idx)[orig_predicted_cls]
                t_retention = 100.0 * float(still_pred.float().mean().item())
                t_flip_rate = 100.0 - t_retention
            else:
                t_retention = np.nan
                t_flip_rate = np.nan

            # B. Random-M Baseline
            if m == 0:
                r_mean_prob = t_mean_prob
                r_mean_fg_prob = t_mean_fg_prob
                r_mean_logit = t_mean_logit
                r_retention = t_retention
                r_flip_rate = t_flip_rate
            else:
                seed_probs, seed_fg_probs, seed_logits, seed_retentions = [], [], [], []
                for s in seeds:
                    rng = random.Random(s + m * 100)
                    if target_layer == "box_head":
                        delta_rows = []
                        for idx_local, idx_c in enumerate(cells_for_cls):
                            active_c = torch.where(cell_max_act[idx_c] > 1e-5)[0].tolist()
                            cand_pool = active_c if len(active_c) >= m_eff else global_active_concepts
                            sampled_m = rng.sample(cand_pool, min(m_eff, len(cand_pool)))
                            sm_t = torch.tensor(sampled_m, dtype=torch.long, device=device)
                            if is_bsf:
                                d_row = torch.einsum("mg,mgk->k", z_blk_cls[idx_local, sm_t, :], W_atoms_dev[sm_t])
                            else:
                                d_row = z_act_cls[idx_local, sm_t] @ W_D_dev[sm_t]
                            if ablation_mode == "mean":
                                d_row = d_row - mean_delta_dev[sm_t].sum(dim=0)
                            delta_rows.append(d_row)
                        r_logits_s = logits_full[cells_t] - torch.stack(delta_rows, dim=0)
                    else:
                        r_rois = []
                        for idx_c in cells_for_cls:
                            active_c = torch.where(cell_max_act[idx_c] > 1e-5)[0].tolist()
                            cand_pool = active_c if len(active_c) >= m_eff else global_active_concepts
                            sampled_m = rng.sample(cand_pool, min(m_eff, len(cand_pool)))
                            if is_bsf:
                                contrib_m = sum(z_blk_roi[idx_c, :, c, :] @ atoms[c] for c in sampled_m)
                            else:
                                contrib_m = sum(z_roi[idx_c, :, c:c + 1] * D[c:c + 1, :] for c in sampled_m)
                            if ablation_mode == "mean":
                                mean_m = mean_roi_contrib[sampled_m].sum(dim=0)
                                roi_mod = (roi_hat_full[idx_c] - contrib_m + mean_m).view(11, 11, 256).permute(2, 0, 1)
                            else:
                                roi_mod = (roi_hat_full[idx_c] - contrib_m).view(11, 11, 256).permute(2, 0, 1)
                            r_rois.append(roi_mod)
                        with torch.no_grad():
                            r_logits_s = cls_score(box_head(torch.stack(r_rois, dim=0)))

                    r_probs_s = torch.softmax(r_logits_s, dim=-1)
                    r_fg_probs_s = torch.softmax(r_logits_s[:, fg_idx_t], dim=-1)
                    seed_probs.append(float(r_probs_s[:, y_idx].mean().item()))
                    seed_fg_probs.append(float(r_fg_probs_s[:, p_pos].mean().item()))
                    seed_logits.append(float(r_logits_s[:, y_idx].mean().item()))

                    if has_orig_pred:
                        still_r = (r_logits_s[:, 1:9].argmax(dim=-1) + 1 == y_idx)[orig_predicted_cls]
                        seed_retentions.append(100.0 * float(still_r.float().mean().item()))

                r_mean_prob = float(np.mean(seed_probs))
                r_mean_fg_prob = float(np.mean(seed_fg_probs))
                r_mean_logit = float(np.mean(seed_logits))
                r_retention = float(np.mean(seed_retentions)) if seed_retentions else np.nan
                r_flip_rate = (100.0 - r_retention) if not np.isnan(r_retention) else np.nan

            curve_rows.append({
                "ablation_mode": ablation_mode,
                "class_name": cls_name,
                "m": m,
                "targeted_mean_prob": t_mean_prob,
                "targeted_mean_fg_prob": t_mean_fg_prob,
                "targeted_mean_logit": t_mean_logit,
                "targeted_class_retention_pct": t_retention,
                "targeted_flip_rate_pct": t_flip_rate,
                "random_mean_prob": r_mean_prob,
                "random_mean_fg_prob": r_mean_fg_prob,
                "random_mean_logit": r_mean_logit,
                "random_class_retention_pct": r_retention,
                "random_flip_rate_pct": r_flip_rate,
            })

    return pd.DataFrame(curve_rows)


def summarize_cross_model_faithfulness(
    all_model_curves: Dict[str, pd.DataFrame],
    ablation_mode: str = "zero",
) -> pd.DataFrame:
    """
    Summarizes AUC of probability drop, top-1/5/16 probability drops, flip rates,
    and targeted-vs-random drop gap using NaN-safe aggregations.
    """
    summary_rows = []

    for sae_type, df_cum in all_model_curves.items():
        class_names = df_cum["class_name"].unique()
        if len(class_names) == 0:
            continue

        auc_list, top1_drops, top5_drops, top16_drops = [], [], [], []
        top1_flips, top5_flips, top16_flips = [], [], []
        targeted_drops_5, random_drops_5 = [], []

        for cls_name in class_names:
            sub = df_cum[df_cum["class_name"] == cls_name].sort_values(by="m")
            if len(sub) == 0:
                continue

            m_vals = sub["m"].values
            t_probs = sub["targeted_mean_prob"].values
            r_probs = sub["random_mean_prob"].values
            t_flips = sub["targeted_flip_rate_pct"].values

            p0 = t_probs[0] if len(t_probs) > 0 else 1.0
            delta_p = np.maximum(0.0, p0 - t_probs)

            if len(m_vals) > 1 and (m_vals[-1] - m_vals[0]) > 0:
                auc_norm = float(np.trapezoid(delta_p, m_vals) / (m_vals[-1] - m_vals[0]))
            else:
                auc_norm = float(np.nanmean(delta_p))
            auc_list.append(auc_norm)

            m_to_idx = {int(m): i for i, m in enumerate(m_vals)}
            if 1 in m_to_idx:
                i1 = m_to_idx[1]
                top1_drops.append(float(p0 - t_probs[i1]))
                top1_flips.append(float(t_flips[i1]))
            if 5 in m_to_idx:
                i5 = m_to_idx[5]
                top5_drops.append(float(p0 - t_probs[i5]))
                top5_flips.append(float(t_flips[i5]))
                targeted_drops_5.append(float(p0 - t_probs[i5]))
                random_drops_5.append(float(p0 - r_probs[i5]))
            if 16 in m_to_idx:
                i16 = m_to_idx[16]
                top16_drops.append(float(p0 - t_probs[i16]))
                top16_flips.append(float(t_flips[i16]))

        mean_t_drop_5 = float(np.nanmean(targeted_drops_5)) if targeted_drops_5 else np.nan
        mean_r_drop_5 = float(np.nanmean(random_drops_5)) if random_drops_5 else np.nan
        drop_gap_5 = (mean_t_drop_5 - mean_r_drop_5) if (not np.isnan(mean_t_drop_5) and not np.isnan(mean_r_drop_5)) else np.nan
        ratio_top5 = (mean_t_drop_5 / mean_r_drop_5) if (not np.isnan(mean_r_drop_5) and mean_r_drop_5 > 1e-4) else np.nan

        summary_rows.append({
            "ablation_mode": ablation_mode,
            "sae_type": sae_type,
            "auc_prob_drop": float(np.nanmean(auc_list)) if auc_list else np.nan,
            "top1_prob_drop": float(np.nanmean(top1_drops)) if top1_drops else np.nan,
            "top5_prob_drop": float(np.nanmean(top5_drops)) if top5_drops else np.nan,
            "top16_prob_drop": float(np.nanmean(top16_drops)) if top16_drops else np.nan,
            "top1_flip_rate_pct": float(np.nanmean(top1_flips)) if top1_flips else np.nan,
            "top5_flip_rate_pct": float(np.nanmean(top5_flips)) if top5_flips else np.nan,
            "top16_flip_rate_pct": float(np.nanmean(top16_flips)) if top16_flips else np.nan,
            "targeted_drop_5": mean_t_drop_5,
            "random_drop_5": mean_r_drop_5,
            "drop_gap_5": drop_gap_5,
            "targeted_vs_random_drop_ratio_top5": ratio_top5,
        })

    return pd.DataFrame(summary_rows)


# ==============================================================================
# Section F: Three Publication-Quality Visualizations
# ==============================================================================

def plot_causal_attribution_heatmap(
    df_single: pd.DataFrame,
    sae_type: str,
    save_path: str,
    rank_metric: str = "mean_margin_drop",
):
    """
    Visualization 1:
    Heatmap of top concepts per Bethesda class showing Mean Contrastive Margin Drop
    (or Mean Logit Drop) with diverging RdBu_r colormap centered at 0.0.
    """
    selected_concepts: List[int] = []
    concept_labels: List[str] = []

    use_margin = (f"{rank_metric}_{PRIMARY_CLINICAL_CLASSES[0]}" in df_single.columns)
    prefix = rank_metric if use_margin else "mean_logit_drop"

    for cls_name in PRIMARY_CLINICAL_CLASSES:
        col = f"{prefix}_{cls_name}"
        if col in df_single.columns:
            top_for_c = df_single.sort_values(by=col, ascending=False)
            cnt = 0
            for cid in top_for_c["concept_id"].tolist():
                row_c = df_single[df_single["concept_id"] == cid].iloc[0]
                if row_c[col] > 0.0 and cid not in selected_concepts and len(selected_concepts) < 28:
                    selected_concepts.append(cid)
                    top_cls = row_c.get("top_causal_class", cls_name)
                    concept_labels.append(f"C{cid}\n({top_cls})")
                    cnt += 1
                if cnt >= 3:
                    break

    if len(selected_concepts) < 8:
        for cid in df_single["concept_id"].tolist():
            if cid not in selected_concepts and len(selected_concepts) < 24:
                row_c = df_single[df_single["concept_id"] == cid].iloc[0]
                selected_concepts.append(cid)
                top_cls = row_c.get("top_causal_class", "UNK")
                concept_labels.append(f"C{cid}\n({top_cls})")

    matrix = np.zeros((len(PRIMARY_CLINICAL_CLASSES), len(selected_concepts)), dtype=np.float32)
    for r_idx, cls_name in enumerate(PRIMARY_CLINICAL_CLASSES):
        col = f"{prefix}_{cls_name}"
        for c_idx, cid in enumerate(selected_concepts):
            matrix[r_idx, c_idx] = float(df_single.loc[df_single["concept_id"] == cid, col].values[0])

    fig_w = max(12, int(len(selected_concepts) * 0.72))
    fig, ax = plt.subplots(figsize=(fig_w, 7), dpi=300)

    vmax = max(0.05, float(np.percentile(np.abs(matrix), 98)))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(matrix, cmap=plt.cm.RdBu_r, norm=norm, aspect="auto")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    lbl = r"Mean Margin Drop ($\Delta$Margin)" if prefix == "mean_margin_drop" else r"Mean Logit Drop ($\Delta$Logit)"
    cbar.set_label(lbl, fontsize=11, fontweight="bold")

    ax.set_xticks(np.arange(len(selected_concepts)))
    ax.set_yticks(np.arange(len(PRIMARY_CLINICAL_CLASSES)))
    ax.set_xticklabels(concept_labels, fontsize=8, fontweight="bold", rotation=45, ha="right")
    ax.set_yticklabels(PRIMARY_CLINICAL_CLASSES, fontsize=10, fontweight="bold")

    for r in range(len(PRIMARY_CLINICAL_CLASSES)):
        for c in range(len(selected_concepts)):
            val = matrix[r, c]
            text_color = "white" if abs(val) > (vmax * 0.55) else "black"
            ax.text(c, r, f"{val:+.2f}", ha="center", va="center", color=text_color, fontsize=7.5, fontweight="bold")

    ax.set_title(
        f"Causal Concept Occlusion Attribution ({sae_type})\n"
        f"(Positive = Pro-Class Causal Support, Negative = Anti-Class Suppression)",
        fontsize=12, fontweight="bold", pad=12
    )
    ax.set_xlabel("Learned SAE / BSF Concepts", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Bethesda Clinical Class", fontsize=11, fontweight="bold", labelpad=8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved Causal Attribution Heatmap to {save_path}")


def plot_cumulative_occlusion_curves(
    df_cum: pd.DataFrame,
    sae_type: str,
    save_path: str
):
    """
    Visualization 2:
    2x4 grid of subplots showing relative True-Class Probability Retention (%)
    under Targeted Top-M Occlusion vs. Random-M Baseline.
    """
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=300)
    axes_flat = axes.flatten()

    for i, cls_name in enumerate(PRIMARY_CLINICAL_CLASSES):
        ax = axes_flat[i]
        sub = df_cum[df_cum["class_name"] == cls_name].sort_values(by="m")

        if len(sub) == 0:
            ax.text(0.5, 0.5, f"No cells for {cls_name}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(cls_name, fontsize=11, fontweight="bold")
            continue

        m_vals = sub["m"].values
        t_probs = sub["targeted_mean_prob"].values
        r_probs = sub["random_mean_prob"].values

        p0 = max(float(t_probs[0]), 1e-6)
        t_retention = np.clip(100.0 * (t_probs / p0), 0.0, 100.0)
        r_retention = np.clip(100.0 * (r_probs / p0), 0.0, 100.0)

        line_color = BETHESDA_COLORS.get(cls_name, "#2ca02c")

        ax.plot(
            m_vals, t_retention,
            marker="o", markersize=6, linewidth=2.5,
            color=line_color, label="Targeted Top-M"
        )
        ax.plot(
            m_vals, r_retention,
            marker="s", markersize=5, linewidth=1.8, linestyle="--",
            color="#7f7f7f", alpha=0.85, label="Random-M Baseline"
        )

        m_to_idx = {int(m): k for k, m in enumerate(m_vals)}
        if 5 in m_to_idx:
            k5 = m_to_idx[5]
            drop5 = 100.0 - t_retention[k5]
            ax.annotate(
                f"-{drop5:.1f}% @ m=5",
                xy=(5, t_retention[k5]),
                xytext=(6, min(95, t_retention[k5] + 12)),
                fontsize=7.5, fontweight="bold", color=line_color,
                arrowprops=dict(arrowstyle="->", color=line_color, lw=1.2)
            )

        if 16 in m_to_idx:
            k16 = m_to_idx[16]
            drop16 = 100.0 - t_retention[k16]
            ax.annotate(
                f"-{drop16:.1f}% @ m=16",
                xy=(16, t_retention[k16]),
                xytext=(17, min(80, t_retention[k16] + 12)),
                fontsize=7.5, fontweight="bold", color="#a00000",
                arrowprops=dict(arrowstyle="->", color="#a00000", lw=1.2)
            )

        ax.set_title(cls_name, fontsize=11, fontweight="bold", color=line_color)
        ax.set_xlabel("Number of Occluded Concepts ($m$)", fontsize=9, fontweight="bold")
        ax.set_ylabel("True-Class Prob Retention (%)", fontsize=9, fontweight="bold")
        ax.set_ylim(-2, 105)
        ax.set_xlim(-0.5, 32.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=8, framealpha=0.85)

    fig.suptitle(
        f"Causal Concept Occlusion Curves: Class Confidence Decay ({sae_type})\n"
        "(Targeted Top-M Concept Occlusion vs. Random-M Baseline across Ground-Truth Bethesda Cells)",
        fontsize=14, fontweight="bold", y=0.99
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved Cumulative Occlusion Curves to {save_path}")


def plot_qualitative_occlusion_panels(
    occ_res: Dict[str, Any],
    cached_data: Dict[str, Any],
    sam3_model: nn.Module,
    metadata: List[Dict[str, Any]],
    df_single: pd.DataFrame,
    class_to_logit_idx: Dict[str, int],
    logit_idx_to_class: Dict[int, str],
    sae_type: str,
    save_path: str,
    ablation_mode: str = "zero",
    patch_size: int = 160,
    device: Optional[torch.device] = None,
):
    """
    Visualization 3:
    6 representative classes x 3 columns:
    Col 1: Original 160x160 RGB patch centered on GT cell with dashed bbox.
    Col 2: RoI Concept HiResCAM (box_head) or RoI spatial activation (fpn) of top occluded concept C{c*}.
    Col 3: Grouped horizontal bar chart of 8 Bethesda class probabilities Before vs. After occlusion,
           aligned strictly via get_ordered_logit_indices(PRIMARY_CLINICAL_CLASSES, class_to_logit_idx).
    """
    if device is None:
        device = next(sam3_model.parameters()).device

    rep_classes = ["NILM", "ENDOCERVICAL", "LSIL", "HSIL", "SCC", "ASC-H"]
    cell_classes = [r["class_name"] for r in metadata]

    ordered_idx = get_ordered_logit_indices(PRIMARY_CLINICAL_CLASSES, class_to_logit_idx)
    assert len(ordered_idx) == len(PRIMARY_CLINICAL_CLASSES), "Logit index length mismatch"
    assert all(
        logit_idx_to_class.get(idx) == cls_n
        for idx, cls_n in zip(ordered_idx, PRIMARY_CLINICAL_CLASSES)
    ), f"Label-index alignment mismatch: {ordered_idx} vs {PRIMARY_CLINICAL_CLASSES}"

    probs_full = occ_res["probs_full"].detach().cpu()    # [N, 9]
    logits_full = occ_res["logits_full"].detach().cpu()  # [N, 9]
    roi_spatial_activations = occ_res.get("roi_spatial_activations", None)
    if roi_spatial_activations is not None:
        roi_spatial_activations = roi_spatial_activations.detach().cpu()

    pooled_rois = cached_data.get("pooled_rois", None)
    target_layer = occ_res["target_layer"]
    is_bsf = occ_res["is_bsf"]
    sae_model = occ_res["sae_model"]

    selected_rows = []
    cid_logits_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    for cls_name in rep_classes:
        if cls_name not in class_to_logit_idx:
            continue
        y_idx = class_to_logit_idx[cls_name]
        candidate_indices = [i for i, c in enumerate(cell_classes) if c == cls_name]
        if not candidate_indices:
            continue

        col = f"mean_margin_drop_{cls_name}" if f"mean_margin_drop_{cls_name}" in df_single.columns else f"mean_logit_drop_{cls_name}"
        top_concept_id = int(df_single.sort_values(by=col, ascending=False)["concept_id"].iloc[0])

        if top_concept_id not in cid_logits_cache:
            l_minus = _get_single_concept_logits_minus_c(occ_res, top_concept_id, ablation_mode, device)
            p_minus = torch.softmax(l_minus, dim=-1)
            cid_logits_cache[top_concept_id] = (l_minus, p_minus)

        l_minus_cid, p_minus_cid = cid_logits_cache[top_concept_id]

        best_cell_idx = None
        best_score = -1e9
        for idx_c in candidate_indices:
            p_orig = float(probs_full[idx_c, y_idx])
            p_minus = float(p_minus_cid[idx_c, y_idx])
            dp = p_orig - p_minus
            flip = int((l_minus_cid[idx_c, 1:9].argmax(dim=-1) + 1) != y_idx)
            score = (flip * 5.0) + (dp * 2.0) + p_orig
            if score > best_score:
                best_score = score
                best_cell_idx = idx_c

        if best_cell_idx is not None:
            selected_rows.append((cls_name, best_cell_idx, top_concept_id))

    if not selected_rows:
        print("[WARNING] Could not find suitable cells for qualitative occlusion panels.")
        return

    num_rows = len(selected_rows)
    fig, axes = plt.subplots(num_rows, 3, figsize=(16, 3.2 * num_rows), dpi=300)
    if num_rows == 1:
        axes = np.expand_dims(axes, 0)

    half_patch = patch_size // 2
    img_cache: Dict[str, np.ndarray] = {}

    for row_idx, (cls_name, cell_idx, cid) in enumerate(selected_rows):
        cell_meta = metadata[cell_idx]
        y_idx = class_to_logit_idx[cls_name]
        img_path = cell_meta["image_path"]
        img_filename = cell_meta["image_filename"]
        l_minus_cid, p_minus_cid = cid_logits_cache[cid]

        if img_path not in img_cache:
            try:
                pil_img = Image.open(img_path).convert("RGB")
                img_t = TVF.to_tensor(pil_img)
                img_pad, _, _ = sam3_resize_longest_side_and_pad_square(img_t, target_size=1008)
                img_cache[img_path] = img_pad.permute(1, 2, 0).numpy()
            except Exception:
                img_cache[img_path] = np.zeros((1008, 1008, 3), dtype=np.float32)

        img_np = img_cache[img_path]

        cx = int(round(cell_meta["cx_pad"]))
        cy = int(round(cell_meta["cy_pad"]))
        y1 = max(0, cy - half_patch)
        y2 = min(1008, cy + half_patch)
        x1 = max(0, cx - half_patch)
        x2 = min(1008, cx + half_patch)

        patch_rgb = img_np[y1:y2, x1:x2]

        bx1 = cell_meta["x1_pad"] - x1
        by1 = cell_meta["y1_pad"] - y1
        bw = cell_meta["x2_pad"] - cell_meta["x1_pad"]
        bh = cell_meta["y2_pad"] - cell_meta["y1_pad"]
        box_color = BETHESDA_COLORS.get(cls_name, "#00ff00")

        # Col 1: Original RGB Patch
        ax1 = axes[row_idx, 0]
        ax1.imshow(patch_rgb)
        rect1 = patches.Rectangle(
            (bx1, by1), bw, bh,
            linewidth=2.0, edgecolor=box_color, facecolor="none", linestyle="--"
        )
        ax1.add_patch(rect1)
        ax1.set_title(f"GT: {cls_name} | Image: {img_filename}", fontsize=9, fontweight="bold")
        ax1.axis("off")

        # Col 2: RoI Concept HiResCAM (box_head) or Spatial Activation (fpn)
        ax2 = axes[row_idx, 1]
        ax2.imshow(patch_rgb)
        heatmap_canvas = np.zeros((patch_rgb.shape[0], patch_rgb.shape[1]), dtype=np.float32)

        if target_layer == "box_head" and pooled_rois is not None:
            roi_11x11 = compute_concept_roi_hirescam(
                sam3_model=sam3_model,
                sae_model=sae_model,
                pooled_roi=pooled_rois[cell_idx:cell_idx + 1],
                concept_ids=cid,
                is_bsf=is_bsf,
                mode="hirescam",
            ).numpy()
            col2_title = f"Concept C{cid} RoI HiResCAM (box_head)"
        elif roi_spatial_activations is not None:
            raw_11 = roi_spatial_activations[cell_idx, :, cid].view(11, 11).numpy()
            rmin, rmax = raw_11.min(), raw_11.max()
            roi_11x11 = (raw_11 - rmin) / (rmax - rmin) if (rmax - rmin) > 1e-6 else raw_11
            col2_title = f"Concept C{cid} Activation Heatmap (RoI)"
        else:
            roi_11x11 = np.zeros((11, 11), dtype=np.float32)
            col2_title = f"Concept C{cid} RoI Map"

        bw_int = max(4, int(round(bw)))
        bh_int = max(4, int(round(bh)))
        roi_t = torch.tensor(roi_11x11, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        roi_upsampled = F.interpolate(roi_t, size=(bh_int, bw_int), mode="bilinear", align_corners=False)[0, 0].numpy()

        by1_i = int(round(by1))
        bx1_i = int(round(bx1))
        dst_y1 = max(0, by1_i)
        dst_x1 = max(0, bx1_i)
        dst_y2 = min(patch_rgb.shape[0], by1_i + bh_int)
        dst_x2 = min(patch_rgb.shape[1], bx1_i + bw_int)
        src_y1 = dst_y1 - by1_i
        src_x1 = dst_x1 - bx1_i
        src_y2 = src_y1 + (dst_y2 - dst_y1)
        src_x2 = src_x1 + (dst_x2 - dst_x1)
        if dst_y2 > dst_y1 and dst_x2 > dst_x1:
            heatmap_canvas[dst_y1:dst_y2, dst_x1:dst_x2] = roi_upsampled[src_y1:src_y2, src_x1:src_x2]

        ax2.imshow(heatmap_canvas, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        rect2 = patches.Rectangle(
            (bx1, by1), bw, bh,
            linewidth=1.8, edgecolor=box_color, facecolor="none", linestyle="--"
        )
        ax2.add_patch(rect2)
        ax2.set_title(col2_title, fontsize=9, fontweight="bold")
        ax2.axis("off")

        # Col 3: Strictly Label-Aligned Grouped Horizontal Bar Chart
        ax3 = axes[row_idx, 2]
        p_full_vec = probs_full[cell_idx, ordered_idx].numpy()
        p_minus_vec = p_minus_cid[cell_idx, ordered_idx].numpy()

        p_before_true = float(probs_full[cell_idx, y_idx])
        p_after_true = float(p_minus_cid[cell_idx, y_idx])
        delta_p = p_before_true - p_after_true

        pred_before_idx = int(logits_full[cell_idx, 1:9].argmax().item() + 1)
        pred_after_idx = int(l_minus_cid[cell_idx, 1:9].argmax().item() + 1)
        pred_before_cls = logit_idx_to_class.get(pred_before_idx, "UNK")
        pred_after_cls = logit_idx_to_class.get(pred_after_idx, "UNK")

        y_pos = np.arange(len(PRIMARY_CLINICAL_CLASSES))
        bar_height = 0.38

        ax3.barh(y_pos + bar_height / 2, p_full_vec, height=bar_height, color="#1f77b4", label="Full SAE", alpha=0.85)
        ax3.barh(y_pos - bar_height / 2, p_minus_vec, height=bar_height, color="#d62728", label=f"Occluded C{cid}", alpha=0.85)

        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(PRIMARY_CLINICAL_CLASSES, fontsize=8, fontweight="bold")
        ax3.set_xlim(0.0, 1.05)
        ax3.set_xlabel("Predicted Probability", fontsize=8, fontweight="bold")
        ax3.grid(True, linestyle="--", alpha=0.3, axis="x")

        title_color = "#d62728" if pred_before_cls != pred_after_cls else "black"
        ax3.set_title(
            rf"$\Delta P$({cls_name}) = -{delta_p:.2f} | Before: {pred_before_cls} $\rightarrow$ After: {pred_after_cls}",
            fontsize=8.5, fontweight="bold", color=title_color
        )
        if row_idx == 0:
            ax3.legend(loc="upper right", fontsize=8, framealpha=0.85)

    fig.suptitle(
        f"Qualitative Concept Occlusion Analysis ({sae_type}, {ablation_mode}-ablation)\n"
        "(Col 1: GT Cell Patch | Col 2: RoI Concept HiResCAM | Col 3: Aligned Bethesda Probabilities)",
        fontsize=12, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved Qualitative Occlusion Panels to {save_path}")


# ==============================================================================
# Section G: CLI Arguments & Main Pipeline
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Causal Concept Occlusion Experiment for Learned SAE and BSF Concepts."
    )
    parser.add_argument("--target_layer", type=str, default="box_head", choices=["fpn", "box_head"],
                        help="Target layer: 'box_head' (TwoMLPHead, 1024-D, default) or 'fpn' (256-D)")
    parser.add_argument("--fpn_level", type=str, default="0", choices=["0", "1", "2", "3"],
                        help="Target FPN level when --target_layer fpn (default: '0')")
    parser.add_argument("--sae_types", nargs="+",
                        default=["GrassmannianBSF", "VanillaBSF", "OMPSAE", "MPSAE", "TopKSAE", "RATopKSAE"],
                        help="List of SAE/BSF architectures to evaluate")
    parser.add_argument("--checkpoint_dir", type=str, default="./interpretability_analysis/checkpoints",
                        help="Directory containing trained SAE/BSF checkpoints")
    parser.add_argument("--save_dir", type=str, default="./interpretability_analysis/concept_occlusion_box_head",
                        help="Directory to save occlusion results and plots")
    parser.add_argument("--weight_checkpoint", type=str,
                        default="./weights/rcnn_best_anchors/best_checkpoint.pth",
                        help="Path to trained SAM3 Faster R-CNN checkpoint")
    parser.add_argument("--base_image_dir", type=str, default="",
                        help="Base directory containing RIVA dataset images (auto-discovered if empty)")
    parser.add_argument("--annotations_path", type=str, default="",
                        help="Path to annotations CSV/JSON file or directory (auto-discovered if empty)")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val_test", "val", "all", "train"],
                        help="Dataset split to evaluate (default: 'test', held-out annotated 50%% of val/)")
    parser.add_argument("--ablation_mode", type=str, default="both", choices=["zero", "mean", "both"],
                        help="Concept ablation mode: zero-ablation, mean-ablation, or both (default: 'both')")
    parser.add_argument("--k", type=int, default=32,
                        help="Sparsity parameter k / l0")
    parser.add_argument("--expansion_factor", type=float, default=4.0,
                        help="Expansion factor fallback for hidden dimension")
    parser.add_argument("--block_size", type=int, default=4,
                        help="Block size for BSF models")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size for feature extraction")
    parser.add_argument("--max_images", type=int, default=None,
                        help="Maximum number of images to evaluate (for debugging or fast runs)")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Concept Occlusion Experiment on {device} ({args.target_layer}) ===")

    if args.target_layer == "box_head":
        input_dim = 1024
        if args.checkpoint_dir == "./interpretability_analysis/checkpoints":
            args.checkpoint_dir = "./interpretability_analysis/checkpoints_box_head"
    else:
        input_dim = 256
        if args.save_dir == "./interpretability_analysis/concept_occlusion_box_head":
            args.save_dir = "./interpretability_analysis/concept_occlusion"

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Results will be saved to: {save_dir.resolve()}")
    print(f"[INFO] Checkpoints directory: {Path(args.checkpoint_dir).resolve()}")

    annotation_files = find_annotations_files(args.annotations_path, args.base_image_dir)
    print(f"[INFO] Discovered annotation files: {annotation_files}")
    annotations_by_img, annotations_df = load_all_annotations(annotation_files)

    image_dir = find_image_directory(args.base_image_dir)
    print(f"[INFO] Discovered image root directory: {image_dir}")

    class_to_logit_idx, logit_idx_to_class = build_class_logit_mappings(annotations_df)

    train_paths, val_paths, test_paths = get_data_splits(image_dir)
    if args.split == "test":
        candidate_paths = test_paths
    elif args.split == "val":
        candidate_paths = val_paths
    elif args.split == "train":
        candidate_paths = train_paths
    elif args.split == "all":
        candidate_paths = train_paths + val_paths + test_paths
    else:  # "val_test"
        candidate_paths = val_paths + test_paths

    annotated_eval_paths = []
    for p in candidate_paths:
        fname = os.path.basename(p)
        base_no_ext = os.path.splitext(fname)[0].lower()
        if fname in annotations_by_img or any(os.path.splitext(k)[0].lower() == base_no_ext for k in annotations_by_img):
            annotated_eval_paths.append(p)

    if not annotated_eval_paths:
        print("[WARNING] No images in chosen split matched annotations. Searching entire image directory...")
        all_imgs = [str(f) for ext in ("*.png", "*.jpg") for f in Path(image_dir).rglob(ext)]
        for p in all_imgs:
            fname = os.path.basename(p)
            base_no_ext = os.path.splitext(fname)[0].lower()
            if fname in annotations_by_img or any(os.path.splitext(k)[0].lower() == base_no_ext for k in annotations_by_img):
                annotated_eval_paths.append(p)

    seen_paths = set()
    eval_image_paths = []
    for p in annotated_eval_paths:
        if p not in seen_paths:
            seen_paths.add(p)
            eval_image_paths.append(p)

    if args.max_images is not None and args.max_images > 0:
        eval_image_paths = eval_image_paths[:args.max_images]

    print(f"[INFO] Total evaluation images with GT annotations ({args.split}): {len(eval_image_paths)}")

    eval_dataset = AnnotatedImageDataset(eval_image_paths, target_size=1008)
    dataloader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    sam3_model = load_sam3_rcnn(args.weight_checkpoint, device)

    cached_cell_data = extract_ground_truth_cell_features(
        sam3_model=sam3_model,
        dataloader=dataloader,
        annotations_by_img=annotations_by_img,
        class_to_logit_idx=class_to_logit_idx,
        target_layer=args.target_layer,
        device=device,
        fpn_level=args.fpn_level,
    )

    ablation_modes = ["zero", "mean"] if args.ablation_mode == "both" else [args.ablation_mode]
    curves_by_mode: Dict[str, Dict[str, pd.DataFrame]] = {m: {} for m in ablation_modes}

    for sae_type in args.sae_types:
        print("\n" + "=" * 70)
        print(f"Running Concept Occlusion Experiment for: {sae_type} ({args.target_layer})")
        print("=" * 70)

        try:
            sae_model, is_bsf, num_concepts = build_and_load_sae(
                sae_type=sae_type,
                checkpoint_dir=args.checkpoint_dir,
                device=device,
                input_dim=input_dim,
                expansion_factor=args.expansion_factor,
                k=args.k,
                block_size=args.block_size
            )
        except Exception as e:
            print(f"[ERROR] Could not build/load {sae_type}: {e}. Skipping...")
            continue

        occ_res = run_causal_occlusion_for_model(
            sae_model=sae_model,
            is_bsf=is_bsf,
            num_concepts=num_concepts,
            cached_data=cached_cell_data,
            sam3_model=sam3_model,
            target_layer=args.target_layer,
            class_to_logit_idx=class_to_logit_idx,
            logit_idx_to_class=logit_idx_to_class,
            device=device
        )

        for ab_mode in ablation_modes:
            print(f"\n--- Evaluating {sae_type} ({ab_mode}-ablation) ---")
            df_single = compute_single_concept_causal_attribution(
                occ_res=occ_res,
                metadata=cached_cell_data["metadata"],
                num_concepts=num_concepts,
                class_to_logit_idx=class_to_logit_idx,
                logit_idx_to_class=logit_idx_to_class,
                ablation_mode=ab_mode,
                device=device,
            )
            single_mode_path = save_dir / f"concept_occlusion_single_{sae_type}_{ab_mode}.csv"
            df_single.to_csv(single_mode_path, index=False)
            if ab_mode == ablation_modes[0]:
                df_single.to_csv(save_dir / f"concept_occlusion_single_{sae_type}.csv", index=False)
            print(f"[INFO] Saved single-concept causal attribution to {single_mode_path}")

            df_cum = compute_cumulative_occlusion_curves(
                occ_res=occ_res,
                df_single=df_single,
                metadata=cached_cell_data["metadata"],
                sam3_model=sam3_model,
                class_to_logit_idx=class_to_logit_idx,
                device=device,
                ablation_mode=ab_mode,
                rank_metric="mean_margin_drop",
            )
            cum_mode_path = save_dir / f"concept_occlusion_cumulative_{sae_type}_{ab_mode}.csv"
            df_cum.to_csv(cum_mode_path, index=False)
            if ab_mode == ablation_modes[0]:
                df_cum.to_csv(save_dir / f"concept_occlusion_cumulative_{sae_type}.csv", index=False)
            print(f"[INFO] Saved cumulative occlusion curves to {cum_mode_path}")
            curves_by_mode[ab_mode][sae_type] = df_cum

            heatmap_path = str(save_dir / f"{sae_type}_causal_attribution_heatmap_{ab_mode}.png")
            plot_causal_attribution_heatmap(df_single, sae_type, heatmap_path, rank_metric="mean_margin_drop")
            if ab_mode == ablation_modes[0] and os.path.exists(heatmap_path):
                shutil.copy2(heatmap_path, str(save_dir / f"{sae_type}_causal_attribution_heatmap.png"))

            curves_path = str(save_dir / f"{sae_type}_cumulative_occlusion_curves_{ab_mode}.png")
            plot_cumulative_occlusion_curves(df_cum, sae_type, curves_path)
            if ab_mode == ablation_modes[0] and os.path.exists(curves_path):
                shutil.copy2(curves_path, str(save_dir / f"{sae_type}_cumulative_occlusion_curves.png"))

            panels_path = str(save_dir / f"{sae_type}_qualitative_occlusion_panels_{ab_mode}.png")
            plot_qualitative_occlusion_panels(
                occ_res=occ_res,
                cached_data=cached_cell_data,
                sam3_model=sam3_model,
                metadata=cached_cell_data["metadata"],
                df_single=df_single,
                class_to_logit_idx=class_to_logit_idx,
                logit_idx_to_class=logit_idx_to_class,
                sae_type=sae_type,
                save_path=panels_path,
                ablation_mode=ab_mode,
                device=device,
            )
            if ab_mode == ablation_modes[0] and os.path.exists(panels_path):
                shutil.copy2(panels_path, str(save_dir / f"{sae_type}_qualitative_occlusion_panels.png"))

    all_summaries = []
    for ab_mode in ablation_modes:
        if curves_by_mode[ab_mode]:
            df_sum_mode = summarize_cross_model_faithfulness(curves_by_mode[ab_mode], ablation_mode=ab_mode)
            df_sum_mode.to_csv(save_dir / f"concept_occlusion_summary_all_models_{ab_mode}.csv", index=False)
            all_summaries.append(df_sum_mode)

    if all_summaries:
        df_summary = pd.concat(all_summaries, ignore_index=True)
        summary_csv_path = save_dir / "concept_occlusion_summary_all_models.csv"
        df_summary.to_csv(summary_csv_path, index=False)
        print(f"\n[INFO] Saved Cross-Model Faithfulness Summary to {summary_csv_path}")
        print("\n=== Cross-Model Causal Occlusion Summary ===")
        print(df_summary.to_string(index=False))

    print(f"\n[SUCCESS] Concept Occlusion Experiment completed successfully. Results saved in {save_dir.resolve()}.")


if __name__ == "__main__":
    main()
