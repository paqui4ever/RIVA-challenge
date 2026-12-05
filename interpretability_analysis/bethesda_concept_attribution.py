"""
Bethesda Concept Attribution Pipeline
======================================
Links learned Sparse Autoencoder (SAE) and Block-Sparse Featurizer (BSF) concepts
directly to ground-truth Bethesda clinical cell annotations in the RIVA PAP smear dataset.

Computes:
1. Direct GT-RoI extraction (`box_roi_pool -> box_head`) in `box_head` mode, or FPN spatial max-pooling in `fpn` mode.
2. Clean non-cell background / exudate negative controls (`BG_EXUDATE`).
3. Class-conditional mean activations, fire rates, selectivity ratios, AUROCs, and exact
   Gradient x Contribution + Contrastive Margin causal attribution across all Bethesda classes.
4. Leakage-free Grouped 4D Subspace Linear Probing for BSFs (`StratifiedGroupKFold` by image).
5. Support-filtered heatmaps, Concept HiResCAM overlays, and squamous dysplasia manifold projections.
"""

import os
import sys
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TVF
from torchvision.ops import roi_align
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import TwoSlopeNorm

# Add project root and interpretability_analysis to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from models.sam3_rcnn_v2 import build_sam3_fasterrcnn, sam3_resize_longest_side_and_pad_square
from train_saes import get_data_splits, extract_box_head_spatial_grid
from common_utils import (
    BETHESDA_ALIASES,
    BETHESDA_COLORS,
    CLASS_ID_TO_CANONICAL,
    HIGH_GRADE_SET,
    LOW_GRADE_SET,
    NORMAL_SET,
    PRIMARY_CLINICAL_CLASSES,
    SQUAMOUS_ORDER,
    compute_concept_roi_hirescam,
    get_decoding_dictionary,
    get_ordered_logit_indices,
    infer_ratopk_points_from_state_dict,
    infer_sae_dims_from_state_dict,
    normalize_for_sam3_backbone,
)
from overcomplete import TopKSAE
from custom_saes import (
    RATopKSAE,
    OMPSAE,
    MpSAE as MPSAE,
    BSF,
    VanillaBSF,
    GrassmannianBSF,
)


def safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Computes Pearson correlation safely with zero-variance protection."""
    if len(x) < 3:
        return 0.0
    sx, sy = np.std(x), np.std(y)
    if sx < 1e-8 or sy < 1e-8:
        return 0.0
    r = np.corrcoef(x, y)[0, 1]
    return float(r) if not np.isnan(r) else 0.0


def compute_auroc_safe(y_true_binary: np.ndarray, y_score: np.ndarray) -> float:
    """Calculates AUROC safely, returning 0.5 if single-class or flat."""
    n_pos = int(np.sum(y_true_binary == 1))
    n_neg = int(np.sum(y_true_binary == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true_binary, y_score))
    except Exception:
        # Fallback rank-based Wilcoxon-Mann-Whitney statistic
        ranks = np.argsort(np.argsort(y_score)) + 1
        pos_ranks = ranks[y_true_binary == 1]
        u = float(np.sum(pos_ranks) - n_pos * (n_pos + 1) / 2.0)
        return float(np.clip(u / (n_pos * n_neg), 0.0, 1.0))


# ==============================================================================
# Annotation & Dataset Auto-Discovery
# ==============================================================================

def find_annotations_files(annotations_path: str = "", base_dir: str = "") -> List[str]:
    """Auto-discovers ground-truth annotation CSV/JSON files in the repository."""
    found_files = []
    if annotations_path:
        p = Path(annotations_path)
        if p.is_file():
            return [str(p)]
        if p.is_dir():
            found_files.extend([str(f) for f in p.glob("*.csv") if "sample" not in f.name.lower()])
            if found_files:
                return found_files

    search_roots = []
    if base_dir and os.path.exists(base_dir):
        b = Path(base_dir)
        search_roots.extend([b, b.parent, b.parent.parent])

    search_roots.extend([
        Path("./RIVA/annotations/annotations"),
        Path("./RIVA/annotations"),
        Path("./RIVA final/annotations/annotations"),
        Path("./RIVA final/annotations"),
        Path("./data/RIVA/annotations"),
        Path("./data/annotations"),
        Path("./annotations"),
        Path("./data"),
        Path("/local_data/RIVA/annotations/annotations"),
        Path("/local_data/RIVA/annotations"),
    ])

    for root in search_roots:
        if root.is_dir():
            for name in ["val.csv", "train.csv", "annotations.csv"]:
                f = root / name
                if f.is_file() and str(f) not in found_files:
                    found_files.append(str(f))

    # Deduplicate while preserving order
    seen = set()
    unique_files = []
    for f in found_files:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)

    return unique_files


def load_all_annotations(annotation_files: List[str]) -> Tuple[Dict[str, List[Dict[str, Any]]], pd.DataFrame]:
    """
    Loads bounding boxes and cell coordinates from discovered annotation files.
    Standardizes Bethesda labels to canonical classes.
    """
    all_dfs = []
    for fpath in annotation_files:
        try:
            df = pd.read_csv(fpath)
            # Ensure required columns exist
            if "image_filename" in df.columns and "x" in df.columns and "y" in df.columns:
                all_dfs.append(df)
                print(f"[INFO] Loaded annotations from {fpath} ({len(df)} cells)")
        except Exception as e:
            print(f"[WARNING] Could not read {fpath}: {e}")

    if not all_dfs:
        raise FileNotFoundError(
            "No ground-truth annotation CSV files could be found. "
            "Please specify --annotations_path pointing to train.csv or val.csv."
        )

    combined_df = pd.concat(all_dfs, ignore_index=True).drop_duplicates(subset=["image_filename", "x", "y"])

    # Resolve class names
    canonical_labels = []
    for _, row in combined_df.iterrows():
        raw_name = str(row.get("class_name", "")).strip().upper()
        if raw_name in BETHESDA_ALIASES:
            canonical_labels.append(BETHESDA_ALIASES[raw_name])
        elif "class" in row and pd.notna(row["class"]):
            cid = int(row["class"])
            canonical_labels.append(CLASS_ID_TO_CANONICAL.get(cid, f"CLASS_{cid}"))
        else:
            canonical_labels.append(raw_name if raw_name else "UNKNOWN")

    combined_df["canonical_class"] = canonical_labels

    annotations_by_img: Dict[str, List[Dict[str, Any]]] = {}
    for _, row in combined_df.iterrows():
        fname = str(row["image_filename"]).strip()
        cell_dict = {
            "x": float(row["x"]),
            "y": float(row["y"]),
            "width": float(row.get("width", 100.0)),
            "height": float(row.get("height", 100.0)),
            "class_name": str(row["canonical_class"]),
            "orig_class": row.get("class", -1),
        }
        if fname not in annotations_by_img:
            annotations_by_img[fname] = []
        annotations_by_img[fname].append(cell_dict)

    print(f"[INFO] Total indexed annotated images: {len(annotations_by_img)}, total cells: {len(combined_df)}")
    print("[INFO] Class distribution across loaded annotations:")
    print(combined_df["canonical_class"].value_counts().to_string())

    return annotations_by_img, combined_df


def find_image_directory(base_image_dir: str = "") -> str:
    """Auto-discovers the RIVA images root directory containing train/val/test subfolders."""
    if base_image_dir and os.path.isdir(base_image_dir):
        return base_image_dir

    search_dirs = [
        "./RIVA/images/images",
        "./RIVA/images",
        "./RIVA final/images/images",
        "./data/RIVA/images/images",
        "./data/images",
        "/local_data/RIVA/images/images",
        "/local_data/RIVA/images",
        "./RIVA",
    ]

    for d in search_dirs:
        p = Path(d)
        if p.is_dir() and ((p / "val").is_dir() or (p / "train").is_dir()):
            return str(p.resolve())

    # Fallback to local RIVA if exists
    if os.path.isdir("./RIVA"):
        return str(Path("./RIVA").resolve())

    raise FileNotFoundError(
        "Could not auto-discover RIVA image directory with train/val folders. "
        "Please provide --base_image_dir."
    )


class AnnotatedImageDataset(Dataset):
    """
    Dataset that loads original images, applies SAM3 resize+pad,
    and returns image tensor along with image path and original dimensions.
    """
    def __init__(self, image_paths: List[str], target_size: int = 1008):
        self.image_paths = image_paths
        self.target_size = target_size

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int, int]:
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        w_orig, h_orig = img.size
        img_t = TVF.to_tensor(img)
        img_padded, _, _ = sam3_resize_longest_side_and_pad_square(img_t, target_size=self.target_size)
        return img_padded, img_path, h_orig, w_orig


# ==============================================================================
# Model Loading Helpers
# ==============================================================================

def load_sam3_rcnn(weight_checkpoint: str, device: torch.device) -> nn.Module:
    """Instantiates SAM3 Faster R-CNN and loads checkpoint weights."""
    print("[INFO] Building SAM3 Faster R-CNN backbone...")
    sam3_model = build_sam3_fasterrcnn(trainable_backbone=False)

    ckpt_to_load = weight_checkpoint
    if not (ckpt_to_load and os.path.exists(ckpt_to_load)):
        weight_dir = Path("./weights")
        weight_files = list(weight_dir.rglob("*.pt")) + list(weight_dir.rglob("*.pth"))
        ckpt_to_load = str(weight_files[0]) if weight_files else None

    if ckpt_to_load and os.path.exists(ckpt_to_load):
        print(f"[INFO] Found SAM3 Faster R-CNN weights: {ckpt_to_load}. Loading...")
        state_dict = torch.load(ckpt_to_load, map_location="cpu", weights_only=False)
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        sam3_model.load_state_dict(state_dict, strict=False)
    else:
        print(f"[WARNING] Weight checkpoint {weight_checkpoint} not found. Using initialized SAM3 weights.")

    sam3_model.to(device)
    sam3_model.eval()
    return sam3_model


def build_and_load_sae(
    sae_type: str,
    checkpoint_dir: str,
    device: torch.device,
    input_dim: int = 256,
    expansion_factor: float = 4.0,
    k: int = 16,
    block_size: int = 4
) -> Tuple[nn.Module, bool, int]:
    """
    Builds the requested SAE or BSF model and loads its checkpoint if available,
    auto-inferring dictionary capacity (hidden_dim / n_groups) from saved weights.
    Returns (model, is_bsf, num_concepts).
    """
    is_bsf = sae_type in ("VanillaBSF", "GrassmannianBSF")

    # Check for checkpoint first so dimensions can be auto-inferred
    ckpt_candidates = [
        os.path.join(checkpoint_dir, f"{sae_type}_sae.pt"),
        os.path.join(checkpoint_dir, f"{sae_type}.pt"),
    ]
    loaded_ckpt = None
    st = None
    for ckpt in ckpt_candidates:
        if os.path.exists(ckpt):
            loaded_ckpt = ckpt
            st = torch.load(ckpt, map_location=device, weights_only=False)
            break

    if st is not None:
        hidden_dim, n_groups = infer_sae_dims_from_state_dict(
            sae_type, st, input_dim=input_dim, block_size=block_size,
            default_expansion_factor=expansion_factor
        )
    else:
        hidden_dim = int(input_dim * expansion_factor)
        n_groups = max(1, hidden_dim // block_size)

    loaded_points = None
    if sae_type == "RATopKSAE":
        points_path = os.path.join(checkpoint_dir, "ratopk_points.pt")
        if os.path.exists(points_path):
            loaded_points = torch.load(points_path, map_location=device, weights_only=False)
            if loaded_points.shape[1] != input_dim:
                loaded_points = torch.randn(1024, input_dim, device=device)
        else:
            loaded_points = torch.randn(1024, input_dim, device=device)
        loaded_points = infer_ratopk_points_from_state_dict(st, loaded_points).to(device)
        loaded_points = F.normalize(loaded_points.float(), p=2, dim=-1)

    use_mult = bool(st is not None and "dictionary.multiplier" in st)
    sae_constructors = {
        "TopKSAE": lambda: TopKSAE(input_dim, hidden_dim, top_k=k),
        "RATopKSAE": lambda: RATopKSAE(
            input_dim, hidden_dim, points=loaded_points.to(device), top_k=k, use_multiplier=use_mult
        ),
        "MPSAE": lambda: MPSAE(input_dim, hidden_dim, k=k),
        "OMPSAE": lambda: OMPSAE(input_dim, hidden_dim, k=k),
        "VanillaBSF": lambda: VanillaBSF(input_dim, n_groups=n_groups, group_size=block_size, l0=k),
        "GrassmannianBSF": lambda: GrassmannianBSF(input_dim, n_groups=n_groups, group_size=block_size, l0=k),
    }

    if sae_type not in sae_constructors:
        raise ValueError(f"Unknown SAE type: {sae_type}. Supported: {list(sae_constructors.keys())}")

    model = sae_constructors[sae_type]()
    num_concepts = n_groups if is_bsf else hidden_dim

    if st is not None:
        print(f"[INFO] Found {sae_type} checkpoint: {loaded_ckpt} (num_concepts={num_concepts}). Loading...")
        model.load_state_dict(st, strict=False)
    else:
        print(f"[WARNING] Checkpoint for {sae_type} not found in {checkpoint_dir}. Using initialized model.")

    model.to(device)
    model.eval()
    return model, is_bsf, num_concepts


# ==============================================================================
# Cell Activation Extraction & Spatial Max-Pooling Pipeline
# ==============================================================================

def _build_class_to_logit_idx(annotations_df: Optional[pd.DataFrame] = None) -> Dict[str, int]:
    """Maps canonical Bethesda class names to Faster R-CNN cls_score logit indices (1..8)."""
    mapping: Dict[str, int] = {v: k + 1 for k, v in CLASS_ID_TO_CANONICAL.items()}
    if annotations_df is not None:
        for _, row in annotations_df.iterrows():
            canonical_name = row.get("canonical_class")
            orig_class = row.get("orig_class", row.get("class", None))
            if pd.notna(canonical_name) and pd.notna(orig_class):
                try:
                    c_int = int(orig_class)
                    if 0 <= c_int <= 7:
                        mapping[str(canonical_name)] = c_int + 1
                except (ValueError, TypeError):
                    pass
    return mapping


def _encode_sae_chunked(
    sae_model: nn.Module,
    feats: torch.Tensor,
    is_bsf: bool,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Encodes feature vectors in chunks to bound VRAM for large 16,384-atom 1D SAEs."""
    z_act_parts = []
    z_blk_parts = []
    for start in range(0, len(feats), chunk_size):
        chunk = feats[start:start + chunk_size]
        if is_bsf:
            z_blk = sae_model.encode_blocks(chunk)
            z_act = z_blk.norm(dim=-1)
            z_blk_parts.append(z_blk.detach().cpu())
        else:
            _, z_act, _ = sae_model(chunk)
        z_act_parts.append(z_act.detach().cpu())
    z_act_all = torch.cat(z_act_parts, dim=0)
    z_blk_all = torch.cat(z_blk_parts, dim=0) if is_bsf else None
    return z_act_all, z_blk_all


def extract_cell_activations(
    sam3_model: nn.Module,
    sae_model: nn.Module,
    dataloader: DataLoader,
    annotations_by_img: Dict[str, List[Dict[str, Any]]],
    is_bsf: bool,
    num_concepts: int,
    device: torch.device,
    max_bg_tokens_per_img: int = 20,
    target_layer: str = "box_head",
    fpn_level: str = "0",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Extracts SAM3 representations and SAE/BSF activations for annotated GT cells
    and clean non-cell BG_EXUDATE negative controls.

    - target_layer == 'box_head':
        Extracts exact GT boxes via `box_roi_pool -> box_head -> SAE/BSF` (matching
        Faster R-CNN's exact forward path) and samples non-cell BG_EXUDATE boxes
        (98.44x98.44 px, >=100 px from GT centers, mean RGB > 0.08, inside unpadded bounds)
        through the identical `box_roi_pool -> box_head` pipeline. Also caches 11x11
        pooled RoIs on CPU for Concept HiResCAM.
    - target_layer == 'fpn':
        Extracts normalized FPN Level '1' spatial maps with >=3x3 footprint max-pooling,
        plus 11x11 RoIAlign GT patches for first-order Attribution Patching.
    """
    sam3_model.eval()
    sae_model.eval()

    all_cell_records: List[Dict[str, Any]] = []
    pooled_rois_cpu_list: List[torch.Tensor] = []
    fpn_cell_rois_cpu_list: List[torch.Tensor] = []
    total_annotated_cells = 0
    total_bg_tokens = 0
    rng = np.random.default_rng(42)
    H_feat = 28
    W_feat = 28

    if target_layer == "box_head":
        box_size_bg = 98.4375
        half_bg = box_size_bg / 2.0
        grid_n = 28
        stride_bg = 1008.0 / float(grid_n)

        with torch.no_grad():
            for batch_imgs, batch_paths, batch_h, batch_w in tqdm(
                dataloader, desc="Extracting GT RoI activations (box_head)"
            ):
                B = batch_imgs.shape[0]
                batch_dev = batch_imgs.to(device)
                norm_imgs = normalize_for_sam3_backbone(sam3_model, batch_dev)
                fpn_feats = sam3_model.backbone(norm_imgs)

                batch_boxes_list: List[torch.Tensor] = []
                batch_records_meta: List[Dict[str, Any]] = []

                for b in range(B):
                    img_path = batch_paths[b]
                    img_filename = os.path.basename(img_path)
                    h_orig = int(batch_h[b])
                    w_orig = int(batch_w[b])
                    scale = 1008.0 / float(max(h_orig, w_orig))
                    new_h = int(round(h_orig * scale))
                    new_w = int(round(w_orig * scale))

                    gt_cells = annotations_by_img.get(img_filename, [])
                    if not gt_cells:
                        base_no_ext = os.path.splitext(img_filename)[0].lower()
                        for k_ann, v_ann in annotations_by_img.items():
                            if os.path.splitext(k_ann)[0].lower() == base_no_ext:
                                gt_cells = v_ann
                                break

                    cur_boxes: List[List[float]] = []
                    gt_centers_pad: List[Tuple[float, float]] = []

                    for cell in gt_cells:
                        cx_pad = float(cell["x"]) * scale
                        cy_pad = float(cell["y"]) * scale
                        w_pad = float(cell.get("width", 100.0)) * scale
                        h_pad = float(cell.get("height", 100.0)) * scale

                        x1_pad = max(0.0, min(1008.0, cx_pad - w_pad / 2.0))
                        y1_pad = max(0.0, min(1008.0, cy_pad - h_pad / 2.0))
                        x2_pad = max(0.0, min(1008.0, cx_pad + w_pad / 2.0))
                        y2_pad = max(0.0, min(1008.0, cy_pad + h_pad / 2.0))
                        if x2_pad <= x1_pad + 1.0:
                            x2_pad = min(1008.0, x1_pad + 4.0)
                        if y2_pad <= y1_pad + 1.0:
                            y2_pad = min(1008.0, y1_pad + 4.0)

                        gt_centers_pad.append((cx_pad, cy_pad))
                        cur_boxes.append([x1_pad, y1_pad, x2_pad, y2_pad])
                        batch_records_meta.append({
                            "image_path": img_path,
                            "image_filename": img_filename,
                            "class_name": str(cell["class_name"]),
                            "is_cell": True,
                            "cx_pad": float(cx_pad),
                            "cy_pad": float(cy_pad),
                            "x1_pad": float(x1_pad),
                            "y1_pad": float(y1_pad),
                            "x2_pad": float(x2_pad),
                            "y2_pad": float(y2_pad),
                            "r_grid": int(np.clip(cy_pad * (28.0 / 1008.0), 0, 27)),
                            "c_grid": int(np.clip(cx_pad * (28.0 / 1008.0), 0, 27)),
                        })
                        total_annotated_cells += 1

                    # Sample clean non-cell BG_EXUDATE boxes through the identical box_roi_pool -> box_head path
                    img_b = batch_dev[b]  # (3, 1008, 1008)
                    bg_candidates: List[Tuple[float, float, float, float, float, float]] = []
                    for r in range(grid_n):
                        cy_bg = (r + 0.5) * stride_bg
                        y1_bg = cy_bg - half_bg
                        y2_bg = cy_bg + half_bg
                        if y1_bg < 0.0 or y2_bg > float(new_h):
                            continue
                        for c in range(grid_n):
                            cx_bg = (c + 0.5) * stride_bg
                            x1_bg = cx_bg - half_bg
                            x2_bg = cx_bg + half_bg
                            if x1_bg < 0.0 or x2_bg > float(new_w):
                                continue
                            # Distance constraint: >= 100 px from every GT cell center
                            is_far = True
                            for (gx, gy) in gt_centers_pad:
                                if ((cx_bg - gx) ** 2 + (cy_bg - gy) ** 2) < (100.0 ** 2):
                                    is_far = False
                                    break
                            if not is_far:
                                continue
                            patch_rgb = img_b[:, int(y1_bg):int(y2_bg), int(x1_bg):int(x2_bg)]
                            if patch_rgb.numel() > 0 and float(patch_rgb.mean().item()) > 0.08:
                                bg_candidates.append((x1_bg, y1_bg, x2_bg, y2_bg, cx_bg, cy_bg))

                    if bg_candidates:
                        n_sample = min(len(bg_candidates), max_bg_tokens_per_img)
                        sel_idx = rng.choice(len(bg_candidates), size=n_sample, replace=False)
                        for s_i in sel_idx:
                            x1_bg, y1_bg, x2_bg, y2_bg, cx_bg, cy_bg = bg_candidates[int(s_i)]
                            cur_boxes.append([x1_bg, y1_bg, x2_bg, y2_bg])
                            batch_records_meta.append({
                                "image_path": img_path,
                                "image_filename": img_filename,
                                "class_name": "BG_EXUDATE",
                                "is_cell": False,
                                "cx_pad": float(cx_bg),
                                "cy_pad": float(cy_bg),
                                "x1_pad": float(x1_bg),
                                "y1_pad": float(y1_bg),
                                "x2_pad": float(x2_bg),
                                "y2_pad": float(y2_bg),
                                "r_grid": int(np.clip(cy_bg * (28.0 / 1008.0), 0, 27)),
                                "c_grid": int(np.clip(cx_bg * (28.0 / 1008.0), 0, 27)),
                            })
                            total_bg_tokens += 1

                    if cur_boxes:
                        batch_boxes_list.append(torch.tensor(cur_boxes, dtype=torch.float32, device=device))
                    else:
                        batch_boxes_list.append(torch.zeros((0, 4), dtype=torch.float32, device=device))

                if not batch_records_meta:
                    continue

                image_shapes = [(1008, 1008) for _ in range(B)]
                pooled = sam3_model.roi_heads.box_roi_pool(fpn_feats, batch_boxes_list, image_shapes)
                box_feats = sam3_model.roi_heads.box_head(pooled)  # (N_batch_recs, 1024)

                z_act_cpu, z_blk_cpu = _encode_sae_chunked(sae_model, box_feats, is_bsf=is_bsf, chunk_size=512)
                pooled_cpu = pooled.detach().cpu()
                pooled_rois_cpu_list.append(pooled_cpu)

                offset = sum(len(t) for t in pooled_rois_cpu_list[:-1])
                for idx_local, rec_meta in enumerate(batch_records_meta):
                    rec_meta["pooled_activation"] = z_act_cpu[idx_local].numpy()
                    rec_meta["subspace_coords"] = z_blk_cpu[idx_local].numpy() if is_bsf else None
                    rec_meta["roi_cache_idx"] = offset + idx_local
                    all_cell_records.append(rec_meta)

        pooled_rois_tensor = torch.cat(pooled_rois_cpu_list, dim=0) if pooled_rois_cpu_list else None
        fpn_cell_rois_tensor = None
    else:
        activations = {}
        def hook_fn(module, input, output):
            activations[fpn_level] = output[fpn_level].detach()
        handle = sam3_model.backbone.register_forward_hook(hook_fn)

        try:
            with torch.no_grad():
                for batch_imgs, batch_paths, batch_h, batch_w in tqdm(
                    dataloader, desc=f"Extracting cell concept activations (fpn level {fpn_level})"
                ):
                    B = batch_imgs.shape[0]
                    batch_dev = batch_imgs.to(device)
                    _ = sam3_model.backbone(normalize_for_sam3_backbone(sam3_model, batch_dev))
                    feat = activations[fpn_level]
                    B, C, H_feat, W_feat = feat.shape

                    feat_flat = feat.view(B, C, -1).permute(0, 2, 1).contiguous().view(-1, C)

                    if is_bsf:
                        z_blk = sae_model.encode_blocks(feat_flat)
                        z_norm = z_blk.norm(dim=-1)
                        z_spatial = z_norm.view(B, H_feat, W_feat, num_concepts)
                        group_size = z_blk.shape[-1]
                        z_blocks_spatial = z_blk.view(B, H_feat, W_feat, num_concepts, group_size)
                    else:
                        _, z, _ = sae_model(feat_flat)
                        z_spatial = z.view(B, H_feat, W_feat, num_concepts)
                        z_blocks_spatial = None
                        group_size = None

                    z_spatial_cpu = z_spatial.cpu()
                    if is_bsf:
                        z_blocks_spatial_cpu = z_blocks_spatial.cpu()

                    batch_cell_boxes_list: List[torch.Tensor] = []

                    for b in range(B):
                        img_path = batch_paths[b]
                        img_filename = os.path.basename(img_path)
                        h_orig = int(batch_h[b])
                        w_orig = int(batch_w[b])

                        scale = 1008.0 / float(max(h_orig, w_orig))
                        new_h = int(round(h_orig * scale))
                        new_w = int(round(w_orig * scale))

                        gt_cells = annotations_by_img.get(img_filename, [])
                        if not gt_cells:
                            base_no_ext = os.path.splitext(img_filename)[0].lower()
                            for k_ann, v_ann in annotations_by_img.items():
                                if os.path.splitext(k_ann)[0].lower() == base_no_ext:
                                    gt_cells = v_ann
                                    break

                        cell_grid_centers = []
                        cur_img_boxes = []

                        for cell in gt_cells:
                            cx_orig, cy_orig = cell["x"], cell["y"]
                            w_cell_orig = cell.get("width", 100.0)
                            h_cell_orig = cell.get("height", 100.0)
                            cls_name = cell["class_name"]

                            cx_pad = cx_orig * scale
                            cy_pad = cy_orig * scale
                            w_pad = w_cell_orig * scale
                            h_pad = h_cell_orig * scale

                            x1_pad = max(0.0, min(1008.0, cx_pad - w_pad / 2.0))
                            x2_pad = max(0.0, min(1008.0, cx_pad + w_pad / 2.0))
                            y1_pad = max(0.0, min(1008.0, cy_pad - h_pad / 2.0))
                            y2_pad = max(0.0, min(1008.0, cy_pad + h_pad / 2.0))
                            if x2_pad <= x1_pad + 1.0:
                                x2_pad = min(1008.0, x1_pad + 4.0)
                            if y2_pad <= y1_pad + 1.0:
                                y2_pad = min(1008.0, y1_pad + 4.0)
                            cur_img_boxes.append([x1_pad, y1_pad, x2_pad, y2_pad])

                            r_grid = int(np.clip(cy_pad * (H_feat / 1008.0), 0, H_feat - 1))
                            c_grid = int(np.clip(cx_pad * (W_feat / 1008.0), 0, W_feat - 1))
                            cell_grid_centers.append((r_grid, c_grid))

                            r_min = int(np.floor(y1_pad * (H_feat / 1008.0)))
                            r_max = int(np.ceil(y2_pad * (H_feat / 1008.0)))
                            c_min = int(np.floor(x1_pad * (W_feat / 1008.0)))
                            c_max = int(np.ceil(x2_pad * (W_feat / 1008.0)))

                            r_start = max(0, min(r_min, r_grid - 1))
                            r_end = min(H_feat, max(r_max + 1, r_grid + 2))
                            c_start = max(0, min(c_min, c_grid - 1))
                            c_end = min(W_feat, max(c_max + 1, c_grid + 2))

                            sub_z = z_spatial_cpu[b, r_start:r_end, c_start:c_end, :]
                            pooled_z = sub_z.amax(dim=(0, 1)).numpy()

                            subspace_coords = None
                            if is_bsf:
                                sub_z_flat = sub_z.reshape(-1, num_concepts)
                                max_indices = sub_z_flat.argmax(dim=0)
                                sub_blk_flat = z_blocks_spatial_cpu[b, r_start:r_end, c_start:c_end, :, :].reshape(-1, num_concepts, group_size)
                                subspace_coords = sub_blk_flat[max_indices, torch.arange(num_concepts), :].numpy()

                            all_cell_records.append({
                                "image_path": img_path,
                                "image_filename": img_filename,
                                "class_name": cls_name,
                                "is_cell": True,
                                "cx_pad": float(cx_pad),
                                "cy_pad": float(cy_pad),
                                "x1_pad": float(x1_pad),
                                "y1_pad": float(y1_pad),
                                "x2_pad": float(x2_pad),
                                "y2_pad": float(y2_pad),
                                "r_grid": r_grid,
                                "c_grid": c_grid,
                                "pooled_activation": pooled_z,
                                "subspace_coords": subspace_coords,
                                "fpn_roi_idx": total_annotated_cells,
                            })
                            total_annotated_cells += 1

                        if cur_img_boxes:
                            batch_cell_boxes_list.append(torch.tensor(cur_img_boxes, dtype=torch.float32, device=device))
                        else:
                            batch_cell_boxes_list.append(torch.zeros((0, 4), dtype=torch.float32, device=device))

                        # Sample BG_EXUDATE tokens
                        img_tensor_b = batch_dev[b]
                        mean_rgb = img_tensor_b.mean(dim=0, keepdim=True).unsqueeze(0)
                        mean_rgb_pooled = F.adaptive_avg_pool2d(mean_rgb, (H_feat, W_feat)).squeeze().cpu().numpy()

                        stride = 1008.0 / H_feat
                        valid_bg_mask = np.zeros((H_feat, W_feat), dtype=bool)
                        for r in range(1, H_feat - 1):
                            for c in range(1, W_feat - 1):
                                if (r + 0.5) * stride < new_h and (c + 0.5) * stride < new_w:
                                    if mean_rgb_pooled[r, c] > 0.08:
                                        is_far = True
                                        for (cr, cc) in cell_grid_centers:
                                            if max(abs(r - cr), abs(c - cc)) < 3:
                                                is_far = False
                                                break
                                        if is_far:
                                            valid_bg_mask[r, c] = True

                        bg_r_idx, bg_c_idx = np.where(valid_bg_mask)
                        if len(bg_r_idx) > 0:
                            n_sample = min(len(bg_r_idx), max_bg_tokens_per_img)
                            sel_indices = rng.choice(len(bg_r_idx), size=n_sample, replace=False)
                            for s_i in sel_indices:
                                r_bg = bg_r_idx[s_i]
                                c_bg = bg_c_idx[s_i]
                                bg_act = z_spatial_cpu[b, r_bg, c_bg, :].numpy()
                                bg_subspace = z_blocks_spatial_cpu[b, r_bg, c_bg, :, :].numpy() if is_bsf else None
                                cx_bg = (c_bg + 0.5) * stride
                                cy_bg = (r_bg + 0.5) * stride
                                all_cell_records.append({
                                    "image_path": img_path,
                                    "image_filename": img_filename,
                                    "class_name": "BG_EXUDATE",
                                    "is_cell": False,
                                    "cx_pad": float(cx_bg),
                                    "cy_pad": float(cy_bg),
                                    "x1_pad": float(cx_bg - 16),
                                    "y1_pad": float(cy_bg - 16),
                                    "x2_pad": float(cx_bg + 16),
                                    "y2_pad": float(cy_bg + 16),
                                    "r_grid": int(r_bg),
                                    "c_grid": int(c_bg),
                                    "pooled_activation": bg_act,
                                    "subspace_coords": bg_subspace,
                                })
                                total_bg_tokens += 1

                    if any(len(bx) > 0 for bx in batch_cell_boxes_list):
                        roi_align_cells = roi_align(
                            feat,
                            batch_cell_boxes_list,
                            output_size=(11, 11),
                            spatial_scale=float(H_feat) / 1008.0,
                            sampling_ratio=3,
                        )
                        fpn_cell_rois_cpu_list.append(roi_align_cells.detach().cpu())
        finally:
            handle.remove()

        pooled_rois_tensor = None
        fpn_cell_rois_tensor = torch.cat(fpn_cell_rois_cpu_list, dim=0) if fpn_cell_rois_cpu_list else None

    meta = {
        "num_concepts": num_concepts,
        "is_bsf": is_bsf,
        "total_annotated_cells": total_annotated_cells,
        "total_bg_tokens": total_bg_tokens,
        "H_feat": H_feat,
        "W_feat": W_feat,
        "target_layer": target_layer,
        "pooled_rois": pooled_rois_tensor,
        "fpn_cell_rois": fpn_cell_rois_tensor,
    }
    print(f"[INFO] Extracted {total_annotated_cells} annotated cells and {total_bg_tokens} BG_EXUDATE tokens ({target_layer}).")
    return all_cell_records, meta


# ==============================================================================
# Quantitative Bethesda Class Attribution Metrics
# ==============================================================================

def _compute_causal_attribution_arrays(
    cell_records: List[Dict[str, Any]],
    num_concepts: int,
    sam3_model: nn.Module,
    sae_model: nn.Module,
    is_bsf: bool,
    target_layer: str,
    class_to_logit_idx: Dict[str, int],
    meta: Optional[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Computes exact Gradient x Contribution and Contrastive Margin Attribution
    on `box_head` (via W_cls @ u_c) or first-order Attribution Patching on `fpn`
    (via 8-class autograd on pooled RoIs), memory-bounded via chunking.
    """
    cls_score = sam3_model.roi_heads.box_predictor.cls_score
    box_head = sam3_model.roi_heads.box_head
    W_cls = cls_score.weight.detach().to(device)  # [9, 1024]

    fg_indices = get_ordered_logit_indices(PRIMARY_CLINICAL_CLASSES, class_to_logit_idx)
    cls_to_other_fg = {
        cls_name: [k for k in fg_indices if k != class_to_logit_idx[cls_name]]
        for cls_name in PRIMARY_CLINICAL_CLASSES
    }

    cell_indices = [i for i, r in enumerate(cell_records) if r["is_cell"]]
    n_cells = len(cell_indices)
    labels_cell = np.array([cell_records[i]["class_name"] for i in cell_indices])

    # Accumulators of shape (num_concepts,) on CPU float64
    grad_contrib = {c: np.zeros(num_concepts, dtype=np.float64) for c in PRIMARY_CLINICAL_CLASSES}
    margin_grad_contrib = {c: np.zeros(num_concepts, dtype=np.float64) for c in PRIMARY_CLINICAL_CLASSES}
    active_margin_grad_contrib = {c: np.zeros(num_concepts, dtype=np.float64) for c in PRIMARY_CLINICAL_CLASSES}
    fg_obj_sum = np.zeros(num_concepts, dtype=np.float64)
    bg_contrib_sum = np.zeros(num_concepts, dtype=np.float64)

    class_counts = {c: int(np.sum(labels_cell == c)) for c in PRIMARY_CLINICAL_CLASSES}
    active_class_counts = {c: np.zeros(num_concepts, dtype=np.int64) for c in PRIMARY_CLINICAL_CLASSES}

    readout_norms: Dict[str, np.ndarray] = {}
    dysplasia_readout_norm = np.zeros(num_concepts, dtype=np.float64)
    dysplasia_readout_vecs: Optional[np.ndarray] = None

    if n_cells == 0:
        return {
            "grad_contrib": grad_contrib,
            "margin_grad_contrib": margin_grad_contrib,
            "active_margin_grad_contrib": active_margin_grad_contrib,
            "fg_objectness_contrib": fg_obj_sum,
            "bg_contrib": bg_contrib_sum,
            "readout_norms": readout_norms,
            "dysplasia_readout_norm": dysplasia_readout_norm,
            "dysplasia_readout_vecs": dysplasia_readout_vecs,
        }

    if target_layer == "box_head":
        if is_bsf:
            atoms = sae_model.atoms().detach().to(device)  # [C, 4, 1024]
            W_atoms = torch.einsum("cgd,kd->cgk", atoms, W_cls)  # [C, 4, 9]
            for c in PRIMARY_CLINICAL_CLASSES:
                y_c = class_to_logit_idx[c]
                readout_norms[c] = W_atoms[:, :, y_c].norm(dim=-1).detach().cpu().numpy()
            w_dys = W_cls[class_to_logit_idx["SCC"]] - W_cls[class_to_logit_idx["NILM"]]
            dys_vecs_t = torch.einsum("cgd,d->cg", atoms, w_dys)  # [C, 4]
            dysplasia_readout_norm = dys_vecs_t.norm(dim=-1).detach().cpu().numpy()
            dysplasia_readout_vecs = dys_vecs_t.detach().cpu().numpy()
        else:
            D_dec = get_decoding_dictionary(sae_model).to(device)  # [C, 1024]
            W_D = D_dec @ W_cls.T  # [C, 9]

        chunk_size = 256
        with torch.no_grad():
            for start in range(0, n_cells, chunk_size):
                end = min(start + chunk_size, n_cells)
                batch_rec_idx = cell_indices[start:end]
                batch_labels = labels_cell[start:end]

                z_act_chunk = torch.from_numpy(
                    np.stack([cell_records[i]["pooled_activation"] for i in batch_rec_idx], axis=0)
                ).to(device=device, dtype=torch.float32)

                if is_bsf:
                    z_blk_chunk = torch.from_numpy(
                        np.stack([cell_records[i]["subspace_coords"] for i in batch_rec_idx], axis=0)
                    ).to(device=device, dtype=torch.float32)
                    attr_chunk = torch.einsum("ncg,cgk->nck", z_blk_chunk, W_atoms)  # [n_b, C, 9]
                else:
                    attr_chunk = z_act_chunk.unsqueeze(-1) * W_D.unsqueeze(0)  # [n_b, C, 9]

                fg_obj_sum += attr_chunk[:, :, fg_indices].mean(dim=-1).sum(dim=0).double().cpu().numpy()
                bg_contrib_sum += attr_chunk[:, :, 0].sum(dim=0).double().cpu().numpy()

                for c in PRIMARY_CLINICAL_CLASSES:
                    mask_np = (batch_labels == c)
                    if not np.any(mask_np):
                        continue
                    mask_t = torch.from_numpy(mask_np).to(device)
                    y_c = class_to_logit_idx[c]
                    other_fg = cls_to_other_fg[c]

                    attr_c = attr_chunk[mask_t, :, y_c]  # [n_c, C]
                    margin_c = attr_c - attr_chunk[mask_t][:, :, other_fg].mean(dim=-1)
                    active_c = (z_act_chunk[mask_t] > 1e-5)

                    grad_contrib[c] += attr_c.sum(dim=0).double().cpu().numpy()
                    margin_grad_contrib[c] += margin_c.sum(dim=0).double().cpu().numpy()
                    active_margin_grad_contrib[c] += (margin_c * active_c.float()).sum(dim=0).double().cpu().numpy()
                    active_class_counts[c] += active_c.sum(dim=0).long().cpu().numpy()

    elif meta is not None and meta.get("fpn_cell_rois") is not None:
        # Companion fallback for FPN mode: first-order Attribution Patching on pooled RoIs
        fpn_rois = meta["fpn_cell_rois"]  # [n_cells, 256, 11, 11]
        if is_bsf:
            atoms = sae_model.atoms().detach().to(device)
        else:
            D_dec = get_decoding_dictionary(sae_model).to(device)

        chunk_size = 16
        for start in range(0, min(n_cells, len(fpn_rois)), chunk_size):
            end = min(start + chunk_size, n_cells, len(fpn_rois))
            batch_rec_idx = cell_indices[start:end]
            roi_ids = [cell_records[i]["fpn_roi_idx"] for i in batch_rec_idx]
            batch_labels = labels_cell[start:end]
            rois_dev = fpn_rois[roi_ids].to(device)  # [b, 256, 11, 11]
            b_sz = rois_dev.shape[0]
            roi_tokens = rois_dev.permute(0, 2, 3, 1).contiguous().view(b_sz * 121, 256)

            with torch.no_grad():
                if is_bsf:
                    z_blk_flat = sae_model.encode_blocks(roi_tokens)
                    z_act_flat = z_blk_flat.norm(dim=-1)
                    x_hat_flat = sae_model.decode(z_blk_flat)
                    z_blk_roi = z_blk_flat.view(b_sz, 121, num_concepts, -1)
                    z_roi = z_act_flat.view(b_sz, 121, num_concepts)
                else:
                    _, z_flat, x_hat_flat = sae_model(roi_tokens)
                    z_roi = z_flat.view(b_sz, 121, num_concepts)
                    z_blk_roi = None

            roi_hat = x_hat_flat.view(b_sz, 11, 11, 256).permute(0, 3, 1, 2).contiguous().detach().requires_grad_(True)
            with torch.enable_grad():
                logits = cls_score(box_head(roi_hat))  # [b, 9]
                attr_chunk = torch.zeros((b_sz, num_concepts, 9), device=device, dtype=torch.float32)
                for k_logit in [0] + fg_indices:
                    grad_roi = torch.autograd.grad(
                        logits[:, k_logit].sum(),
                        roi_hat,
                        retain_graph=(k_logit != fg_indices[-1]),
                    )[0]  # [b, 256, 11, 11]
                    grad_flat = grad_roi.permute(0, 2, 3, 1).contiguous().view(b_sz, 121, 256)
                    if is_bsf:
                        # [b, 121, C, 4] x [C, 4, 256] vs grad_flat [b, 121, 256]
                        g_atoms = torch.einsum("bpd,cgd->bpcg", grad_flat, atoms)
                        attr_k = (z_blk_roi * g_atoms).sum(dim=(1, 3))
                    else:
                        g_d = torch.einsum("bpd,cd->bpc", grad_flat, D_dec)
                        attr_k = (z_roi * g_d).sum(dim=1)
                    attr_chunk[:, :, k_logit] = attr_k.detach()

            z_act_cell = z_roi.max(dim=1).values
            fg_obj_sum += attr_chunk[:, :, fg_indices].mean(dim=-1).sum(dim=0).double().cpu().numpy()
            bg_contrib_sum += attr_chunk[:, :, 0].sum(dim=0).double().cpu().numpy()

            for c in PRIMARY_CLINICAL_CLASSES:
                mask_np = (batch_labels == c)
                if not np.any(mask_np):
                    continue
                mask_t = torch.from_numpy(mask_np).to(device)
                y_c = class_to_logit_idx[c]
                other_fg = cls_to_other_fg[c]

                attr_c = attr_chunk[mask_t, :, y_c]
                margin_c = attr_c - attr_chunk[mask_t][:, :, other_fg].mean(dim=-1)
                active_c = (z_act_cell[mask_t] > 1e-5)

                grad_contrib[c] += attr_c.sum(dim=0).double().cpu().numpy()
                margin_grad_contrib[c] += margin_c.sum(dim=0).double().cpu().numpy()
                active_margin_grad_contrib[c] += (margin_c * active_c.float()).sum(dim=0).double().cpu().numpy()
                active_class_counts[c] += active_c.sum(dim=0).long().cpu().numpy()

    for c in PRIMARY_CLINICAL_CLASSES:
        cnt = max(1, class_counts[c])
        grad_contrib[c] /= float(cnt)
        margin_grad_contrib[c] /= float(cnt)
        act_cnt = np.maximum(active_class_counts[c], 1)
        active_margin_grad_contrib[c] = np.where(
            active_class_counts[c] > 0,
            active_margin_grad_contrib[c] / act_cnt.astype(np.float64),
            0.0,
        )

    fg_objectness_contrib = fg_obj_sum / float(max(1, n_cells))
    bg_contrib = bg_contrib_sum / float(max(1, n_cells))

    return {
        "grad_contrib": grad_contrib,
        "margin_grad_contrib": margin_grad_contrib,
        "active_margin_grad_contrib": active_margin_grad_contrib,
        "fg_objectness_contrib": fg_objectness_contrib,
        "bg_contrib": bg_contrib,
        "readout_norms": readout_norms,
        "dysplasia_readout_norm": dysplasia_readout_norm,
        "dysplasia_readout_vecs": dysplasia_readout_vecs,
    }


def compute_bethesda_enrichment_metrics(
    cell_records: List[Dict[str, Any]],
    num_concepts: int,
    save_path: str,
    sam3_model: Optional[nn.Module] = None,
    sae_model: Optional[nn.Module] = None,
    is_bsf: bool = False,
    target_layer: str = "box_head",
    class_to_logit_idx: Optional[Dict[str, int]] = None,
    meta: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    Computes class-conditional mean activation, fire rate, active count, selectivity ratio,
    cell-vs-background ratio, one-vs-rest AUROC / point-biserial correlation, and
    Gradient x Contribution + Contrastive Margin causal attribution across all Bethesda classes.
    """
    Z_all = np.vstack([rec["pooled_activation"] for rec in cell_records])  # (N, num_concepts)
    labels = np.array([rec["class_name"] for rec in cell_records])
    is_cell = np.array([rec["is_cell"] for rec in cell_records], dtype=bool)

    annotated_indices = np.where(is_cell)[0]
    bg_indices = np.where(~is_cell)[0]

    unique_classes = [c for c in PRIMARY_CLINICAL_CLASSES if np.sum(labels[is_cell] == c) > 0]
    if "BG_EXUDATE" not in unique_classes:
        unique_classes.append("BG_EXUDATE")

    causal_data: Optional[Dict[str, Any]] = None
    if sam3_model is not None and sae_model is not None:
        if class_to_logit_idx is None:
            class_to_logit_idx = _build_class_to_logit_idx(None)
        if device is None:
            device = next(sam3_model.parameters()).device
        causal_data = _compute_causal_attribution_arrays(
            cell_records=cell_records,
            num_concepts=num_concepts,
            sam3_model=sam3_model,
            sae_model=sae_model,
            is_bsf=is_bsf,
            target_layer=target_layer,
            class_to_logit_idx=class_to_logit_idx,
            meta=meta,
            device=device,
        )
        if meta is not None and causal_data.get("dysplasia_readout_vecs") is not None:
            meta["dysplasia_readout_vecs"] = causal_data["dysplasia_readout_vecs"]

    rows = []

    for j in range(num_concepts):
        z_j = Z_all[:, j]
        row_dict: Dict[str, Any] = {"concept_id": j}

        mean_cells = float(np.mean(z_j[annotated_indices])) if len(annotated_indices) > 0 else 0.0
        mean_bg = float(np.mean(z_j[bg_indices])) if len(bg_indices) > 0 else 0.0
        cell_vs_bg_ratio = (mean_cells + 1e-3) / (mean_bg + 1e-3)
        row_dict["mean_act_all_cells"] = mean_cells
        row_dict["mean_act_bg_exudate"] = mean_bg
        row_dict["cell_vs_bg_ratio"] = cell_vs_bg_ratio
        row_dict["active_cells_total"] = int(np.sum(z_j[annotated_indices] > 1e-5)) if len(annotated_indices) > 0 else 0

        max_selectivity = 0.0
        top_class = "UNKNOWN"

        for c in unique_classes:
            if c == "BG_EXUDATE":
                mask_c = (labels == c)
                mask_not_c = is_cell
            else:
                mask_c = (labels == c) & is_cell
                mask_not_c = (labels != c) & is_cell

            n_c = int(np.sum(mask_c))
            n_not_c = int(np.sum(mask_not_c))

            mean_c = float(np.mean(z_j[mask_c])) if n_c > 0 else 0.0
            mean_not_c = float(np.mean(z_j[mask_not_c])) if n_not_c > 0 else 0.0
            active_cnt_c = int(np.sum(z_j[mask_c] > 1e-5)) if n_c > 0 else 0
            fire_rate_c = float(active_cnt_c / n_c) if n_c > 0 else 0.0
            selectivity_c = (mean_c + 1e-3) / (mean_not_c + 1e-3)

            eval_mask = (mask_c | mask_not_c)
            y_eval = (labels[eval_mask] == c).astype(np.int32)
            z_eval = z_j[eval_mask]

            auroc_c = compute_auroc_safe(y_eval, z_eval)
            r_pb_c = safe_pearson_corr(z_eval, y_eval)

            row_dict[f"mean_act_{c}"] = mean_c
            row_dict[f"active_count_{c}"] = active_cnt_c
            row_dict[f"class_total_{c}"] = n_c
            row_dict[f"fire_rate_{c}"] = fire_rate_c
            row_dict[f"selectivity_{c}"] = selectivity_c
            row_dict[f"auroc_{c}"] = auroc_c
            row_dict[f"r_pb_{c}"] = r_pb_c

            if c != "BG_EXUDATE" and selectivity_c > max_selectivity and (mean_cells + mean_bg) > 1e-4:
                max_selectivity = selectivity_c
                top_class = c

        if (mean_cells + mean_bg) <= 1e-4:
            top_class = "DEAD"
            max_selectivity = 0.0

        # Grouped Dysplasia Categories
        hg_mask = np.isin(labels, list(HIGH_GRADE_SET)) & is_cell
        not_hg_mask = (~np.isin(labels, list(HIGH_GRADE_SET))) & is_cell
        mean_hg = float(np.mean(z_j[hg_mask])) if hg_mask.any() else 0.0
        mean_not_hg = float(np.mean(z_j[not_hg_mask])) if not_hg_mask.any() else 0.0
        sel_hg = (mean_hg + 1e-3) / (mean_not_hg + 1e-3)
        y_hg = hg_mask[is_cell].astype(np.int32)
        auroc_hg = compute_auroc_safe(y_hg, z_j[is_cell])
        row_dict["mean_act_HIGH_GRADE"] = mean_hg
        row_dict["fire_rate_HIGH_GRADE"] = float(np.mean(z_j[hg_mask] > 1e-5)) if hg_mask.any() else 0.0
        row_dict["selectivity_HIGH_GRADE"] = sel_hg
        row_dict["auroc_HIGH_GRADE"] = auroc_hg

        lg_mask = np.isin(labels, list(LOW_GRADE_SET)) & is_cell
        not_lg_mask = (~np.isin(labels, list(LOW_GRADE_SET))) & is_cell
        mean_lg = float(np.mean(z_j[lg_mask])) if lg_mask.any() else 0.0
        mean_not_lg = float(np.mean(z_j[not_lg_mask])) if not_lg_mask.any() else 0.0
        sel_lg = (mean_lg + 1e-3) / (mean_not_lg + 1e-3)
        y_lg = lg_mask[is_cell].astype(np.int32)
        auroc_lg = compute_auroc_safe(y_lg, z_j[is_cell])
        row_dict["mean_act_LOW_GRADE"] = mean_lg
        row_dict["fire_rate_LOW_GRADE"] = float(np.mean(z_j[lg_mask] > 1e-5)) if lg_mask.any() else 0.0
        row_dict["selectivity_LOW_GRADE"] = sel_lg
        row_dict["auroc_LOW_GRADE"] = auroc_lg

        norm_mask = (labels == "NILM") & is_cell
        not_norm_mask = (labels != "NILM") & is_cell
        mean_norm = float(np.mean(z_j[norm_mask])) if norm_mask.any() else 0.0
        mean_not_norm = float(np.mean(z_j[not_norm_mask])) if not_norm_mask.any() else 0.0
        sel_norm = (mean_norm + 1e-3) / (mean_not_norm + 1e-3)
        y_norm = norm_mask[is_cell].astype(np.int32)
        auroc_norm = compute_auroc_safe(y_norm, z_j[is_cell])
        row_dict["mean_act_NORMAL"] = mean_norm
        row_dict["fire_rate_NORMAL"] = float(np.mean(z_j[norm_mask] > 1e-5)) if norm_mask.any() else 0.0
        row_dict["selectivity_NORMAL"] = sel_norm
        row_dict["auroc_NORMAL"] = auroc_norm

        row_dict["top_bethesda_class"] = top_class
        row_dict["max_selectivity"] = max_selectivity

        # Causal Gradient x Contribution & Contrastive Margin Columns
        if causal_data is not None:
            best_causal_cls = "DEAD"
            best_margin = -1e12
            for c in PRIMARY_CLINICAL_CLASSES:
                gc_val = float(causal_data["grad_contrib"][c][j])
                mgc_val = float(causal_data["margin_grad_contrib"][c][j])
                amgc_val = float(causal_data["active_margin_grad_contrib"][c][j])
                row_dict[f"grad_contrib_{c}"] = gc_val
                row_dict[f"margin_grad_contrib_{c}"] = mgc_val
                row_dict[f"active_margin_grad_contrib_{c}"] = amgc_val
                if c in causal_data["readout_norms"]:
                    row_dict[f"readout_norm_{c}"] = float(causal_data["readout_norms"][c][j])
                if (mean_cells + mean_bg) > 1e-4 and mgc_val > best_margin:
                    best_margin = mgc_val
                    best_causal_cls = c

            row_dict["fg_objectness_contrib"] = float(causal_data["fg_objectness_contrib"][j])
            row_dict["bg_contrib"] = float(causal_data["bg_contrib"][j])
            row_dict["top_causal_class"] = best_causal_cls
            row_dict["max_margin_grad_contrib"] = float(best_margin) if best_causal_cls != "DEAD" else 0.0
            if is_bsf and target_layer == "box_head":
                row_dict["dysplasia_readout_norm"] = float(causal_data["dysplasia_readout_norm"][j])

        rows.append(row_dict)

    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(save_path, index=False)
    print(f"[INFO] Saved Bethesda class attribution metrics to {save_path}")
    return df_metrics


# ==============================================================================
# Subspace Linear Probing for BSFs
# ==============================================================================

def run_bsf_subspace_probe(
    cell_records: List[Dict[str, Any]],
    df_metrics: pd.DataFrame,
    save_path: str,
    top_n_blocks: int = 15,
    dysplasia_readout_vecs: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    For candidate cell-selective BSF blocks (active_cells_total >= 50 and
    cell_vs_bg_ratio >= 2.0), fits leakage-free Grouped CV pipelines
    (StandardScaler + class-balanced LogisticRegression inside StratifiedGroupKFold
    grouped by image_filename) across three feature sets:
      1. Full 4D coordinates (z_g)
      2. Unit-normalized direction only (z_g / ||z_g||_2)
      3. Scalar norm only (||z_g||_2)
    Also logs balanced accuracy, Fisher ratio, ordinal Spearman rho across squamous
    progression (NILM..SCC), and exact causal dysplasia readout norm ||D_g(w_SCC - w_NILM)||_2.
    """
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    squamous_grade_map = {cls_n: idx for idx, cls_n in enumerate(SQUAMOUS_ORDER)}

    # Filter active cell-selective candidates
    df_valid = df_metrics.copy()
    if "active_cells_total" in df_valid.columns:
        cand_df = df_valid[(df_valid["active_cells_total"] >= 50) & (df_valid["cell_vs_bg_ratio"] >= 2.0)].copy()
        if len(cand_df) < 4:
            cand_df = df_valid[(df_valid["active_cells_total"] >= 10) & (df_valid["cell_vs_bg_ratio"] >= 1.2)].copy()
        if len(cand_df) == 0:
            cand_df = df_valid[df_valid["active_cells_total"] >= 5].copy()
        if len(cand_df) == 0:
            cand_df = df_valid.copy()
    else:
        cand_df = df_valid.copy()

    if "dysplasia_readout_norm" in cand_df.columns and "mean_act_HIGH_GRADE" in cand_df.columns:
        dys_gap = np.abs(cand_df["mean_act_HIGH_GRADE"] - cand_df["mean_act_NORMAL"])
        cand_df["probe_priority"] = cand_df["dysplasia_readout_norm"] * (1.0 + dys_gap)
    elif "selectivity_HIGH_GRADE" in cand_df.columns and "selectivity_NORMAL" in cand_df.columns:
        dys_gap = (
            np.abs(cand_df["mean_act_HIGH_GRADE"] - cand_df["mean_act_NORMAL"]) +
            np.abs(cand_df["mean_act_LOW_GRADE"] - cand_df["mean_act_NORMAL"])
        )
        cand_df["probe_priority"] = cand_df["cell_vs_bg_ratio"] * (1.0 + dys_gap)
    else:
        cand_df["probe_priority"] = cand_df["cell_vs_bg_ratio"]

    # Evaluate up to max(top_n_blocks * 2, 30) candidates and rank final table by causal_dysplasia_norm * fisher (or f1)
    candidate_blocks = cand_df.sort_values(by="probe_priority", ascending=False)["concept_id"].tolist()[:max(top_n_blocks * 2, 30)]
    print(f"[INFO] Running Grouped BSF Subspace Probes on {len(candidate_blocks)} candidate blocks...")

    probe_results = []
    for g in candidate_blocks:
        coords_list = []
        class_list = []
        group_list = []
        sq_coords = []
        sq_grades = []

        for rec in cell_records:
            if not rec["is_cell"]:
                continue
            act = rec["pooled_activation"][g]
            if act > 1e-5 and rec["subspace_coords"] is not None:
                cls_name = rec["class_name"]
                vec4 = rec["subspace_coords"][g]
                if cls_name in squamous_grade_map:
                    sq_coords.append(vec4)
                    sq_grades.append(squamous_grade_map[cls_name])

                if cls_name in NORMAL_SET:
                    group_label = 0
                elif cls_name in LOW_GRADE_SET:
                    group_label = 1
                elif cls_name in HIGH_GRADE_SET:
                    group_label = 2
                else:
                    continue
                coords_list.append(vec4)
                class_list.append(group_label)
                group_list.append(rec["image_filename"])

        if len(coords_list) < 15 or len(set(class_list)) < 2:
            continue

        X = np.asarray(coords_list, dtype=np.float64)  # (N_act, 4)
        y = np.asarray(class_list, dtype=np.int64)
        groups = np.asarray(group_list)

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X_dir = X / np.maximum(norms, 1e-8)
        X_norm_only = norms

        # Determine Grouped vs Stratified CV safely
        unique_classes = np.unique(y)
        min_groups_per_cls = min(len(set(groups[y == c])) for c in unique_classes)
        min_count_per_cls = int(np.min(np.bincount(y)[unique_classes]))

        if min_groups_per_cls >= 2:
            n_splits = min(5, min_groups_per_cls, min_count_per_cls)
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_groups = groups
            cv_mode = f"StratifiedGroupKFold({n_splits})"
        else:
            n_splits = max(2, min(5, min_count_per_cls))
            if min_count_per_cls < 2:
                continue
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_groups = None
            cv_mode = f"StratifiedKFold({n_splits})"

        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", solver="lbfgs"),
        )

        f1_full = cross_val_score(pipe, X, y, groups=cv_groups, cv=cv, scoring="f1_macro")
        bal_acc = cross_val_score(pipe, X, y, groups=cv_groups, cv=cv, scoring="balanced_accuracy")
        acc_full = cross_val_score(pipe, X, y, groups=cv_groups, cv=cv, scoring="accuracy")
        f1_dir = cross_val_score(pipe, X_dir, y, groups=cv_groups, cv=cv, scoring="f1_macro")
        f1_norm = cross_val_score(pipe, X_norm_only, y, groups=cv_groups, cv=cv, scoring="f1_macro")

        # Standardized Fisher separation ratio (descriptive full-set geometry)
        mean_X = X.mean(axis=0, keepdims=True)
        std_X = X.std(axis=0, keepdims=True) + 1e-6
        X_std = (X - mean_X) / std_X
        centroids = [X_std[y == c].mean(axis=0) for c in unique_classes]
        between_var = np.var(centroids, axis=0).sum()
        within_var = np.mean([np.var(X_std[y == c], axis=0).sum() for c in unique_classes])
        fisher_ratio = float(between_var / max(1e-6, within_var))

        # Most separable principal axis
        _, _, Vt = np.linalg.svd(X - mean_X, full_matrices=False)
        pca_coords = (X - mean_X) @ Vt.T
        axis_f_ratios = []
        for ax_idx in range(X.shape[1]):
            c_means = [pca_coords[y == c, ax_idx].mean() for c in unique_classes]
            b_var = np.var(c_means)
            w_var = np.mean([pca_coords[y == c, ax_idx].var() for c in unique_classes])
            axis_f_ratios.append(float(b_var / max(1e-6, w_var)))
        best_axis_idx = int(np.argmax(axis_f_ratios))
        best_axis = best_axis_idx + 1

        # Ordinal Spearman rho across squamous progression (NILM=0 .. SCC=5)
        causal_dys_norm = 0.0
        if "dysplasia_readout_norm" in df_metrics.columns:
            causal_dys_norm = float(df_metrics.loc[df_metrics["concept_id"] == g, "dysplasia_readout_norm"].values[0])

        ordinal_rho = 0.0
        if len(sq_coords) >= 6 and len(set(sq_grades)) >= 2:
            X_sq = np.asarray(sq_coords, dtype=np.float64)
            y_sq = np.asarray(sq_grades, dtype=np.float64)
            if dysplasia_readout_vecs is not None and np.linalg.norm(dysplasia_readout_vecs[g]) > 1e-8:
                v_dys = dysplasia_readout_vecs[g] / np.linalg.norm(dysplasia_readout_vecs[g])
                proj_sq = X_sq @ v_dys
            else:
                proj_sq = (X_sq - mean_X) @ Vt[best_axis_idx]
            rho_res = spearmanr(y_sq, proj_sq)
            rho_val = float(rho_res.statistic) if hasattr(rho_res, "statistic") else float(rho_res[0])
            if not np.isnan(rho_val):
                ordinal_rho = rho_val

        rank_score = (causal_dys_norm * fisher_ratio) if causal_dys_norm > 0 else float(np.mean(f1_full))

        probe_results.append({
            "block_id": int(g),
            "cv_scheme": cv_mode,
            "active_cells_count": int(len(X)),
            "normal_cells": int(np.sum(y == 0)),
            "low_grade_cells": int(np.sum(y == 1)),
            "high_grade_cells": int(np.sum(y == 2)),
            "cv_accuracy_mean": float(np.mean(acc_full)),
            "cv_accuracy_std": float(np.std(acc_full)),
            "cv_balanced_accuracy_mean": float(np.mean(bal_acc)),
            "cv_macro_f1_mean": float(np.mean(f1_full)),
            "cv_macro_f1_full4d": float(np.mean(f1_full)),
            "cv_macro_f1_std": float(np.std(f1_full)),
            "cv_macro_f1_direction_only": float(np.mean(f1_dir)),
            "cv_macro_f1_norm_only": float(np.mean(f1_norm)),
            "fisher_separation_ratio": fisher_ratio,
            "ordinal_spearman_rho": ordinal_rho,
            "causal_dysplasia_norm": causal_dys_norm,
            "most_separable_subspace_axis": best_axis,
            "cell_vs_bg_ratio": float(df_metrics.loc[df_metrics["concept_id"] == g, "cell_vs_bg_ratio"].values[0]),
            "rank_score": rank_score,
        })

    df_probe = pd.DataFrame(probe_results)
    if len(df_probe) > 0:
        sort_col = "cv_macro_f1_full4d" if "cv_macro_f1_full4d" in df_probe.columns else "rank_score"
        df_probe = df_probe.sort_values(by=[sort_col, "rank_score"], ascending=False).head(top_n_blocks).reset_index(drop=True)
    df_probe.to_csv(save_path, index=False)
    print(f"[INFO] Saved BSF Subspace Probe results ({len(df_probe)} blocks) to {save_path}")
    return df_probe


# ==============================================================================
# Visualization 1: Clustered Bethesda Heatmap (Causal Margin & Activation)
# ==============================================================================

def _filter_by_support(df_metrics: pd.DataFrame, cls_name: str) -> pd.DataFrame:
    """Enforces fire_rate >= 0.05 and active_count >= 5 (fallback 3 if n_c < 20)."""
    fr_col = f"fire_rate_{cls_name}"
    ac_col = f"active_count_{cls_name}"
    tot_col = f"class_total_{cls_name}"

    sub = df_metrics.copy()
    if fr_col in sub.columns:
        n_c = int(sub[tot_col].max()) if tot_col in sub.columns else 100
        min_supp = 5 if n_c >= 20 else (3 if n_c >= 3 else 1)
        mask = (sub[fr_col] >= 0.05)
        if ac_col in sub.columns:
            mask = mask & (sub[ac_col] >= min_supp)
        filtered = sub[mask]
        if len(filtered) > 0:
            return filtered
    return sub


def _plot_standardized_activation_heatmap(
    df_metrics: pd.DataFrame,
    sae_type: str,
    save_path: str,
    top_n_concepts: int = 25
):
    """Generates fire-rate-filtered standardized activation heatmap."""
    eval_classes = [c for c in PRIMARY_CLINICAL_CLASSES if f"mean_act_{c}" in df_metrics.columns]
    eval_classes.append("BG_EXUDATE")

    active_df = df_metrics[(df_metrics["mean_act_all_cells"] + df_metrics["mean_act_bg_exudate"]) > 1e-4].copy()
    if len(active_df) == 0:
        active_df = df_metrics.copy()

    selected_concepts = []
    for c in eval_classes:
        sel_col = f"selectivity_{c}"
        if sel_col in active_df.columns:
            valid_c_df = _filter_by_support(active_df, c)
            if c == "BG_EXUDATE":
                bg_df = valid_c_df[valid_c_df["mean_act_bg_exudate"] > 1e-4]
                if len(bg_df) > 0:
                    valid_c_df = bg_df
            top_c = valid_c_df.sort_values(by=sel_col, ascending=False)["concept_id"].tolist()
            count = 0
            for cid in top_c:
                if cid not in selected_concepts:
                    selected_concepts.append(cid)
                    count += 1
                if count >= 3:
                    break

    overall_top = active_df.sort_values(by="max_selectivity", ascending=False)["concept_id"].tolist()
    for cid in overall_top:
        if cid not in selected_concepts:
            selected_concepts.append(cid)
        if len(selected_concepts) >= top_n_concepts:
            break
    selected_concepts = selected_concepts[:top_n_concepts]

    act_matrix = np.zeros((len(eval_classes), len(selected_concepts)), dtype=np.float32)
    for j_idx, cid in enumerate(selected_concepts):
        row = df_metrics.loc[df_metrics["concept_id"] == cid].iloc[0]
        for i_idx, c in enumerate(eval_classes):
            act_matrix[i_idx, j_idx] = row["mean_act_bg_exudate"] if c == "BG_EXUDATE" else row[f"mean_act_{c}"]

    means = act_matrix.mean(axis=0, keepdims=True)
    stds = act_matrix.std(axis=0, keepdims=True) + 1e-6
    z_matrix = (act_matrix - means) / stds

    fig, ax = plt.subplots(figsize=(max(14, len(selected_concepts) * 0.55), 7.5), dpi=300)
    im = ax.imshow(z_matrix, cmap=plt.cm.RdYlBu_r, aspect="auto", vmin=-2.0, vmax=2.5)

    ax.set_xticks(np.arange(len(selected_concepts)))
    col_labels = [
        f"C{cid}\n({df_metrics.loc[df_metrics['concept_id'] == cid, 'top_bethesda_class'].values[0]})"
        for cid in selected_concepts
    ]
    ax.set_xticklabels(col_labels, fontsize=8, rotation=45, ha="right", fontweight="medium")
    ax.set_yticks(np.arange(len(eval_classes)))
    ax.set_yticklabels(eval_classes, fontsize=10, fontweight="bold")

    for i in range(len(eval_classes)):
        for j in range(len(selected_concepts)):
            val = z_matrix[i, j]
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center",
                    color="white" if abs(val) > 1.2 else "black", fontsize=7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Standardized Activation (Z-score)", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=8)

    plt.title(
        f"Bethesda Class Concept Activation Heatmap (Support-Filtered): {sae_type}\n"
        f"(Top {len(selected_concepts)} Concepts, Fire Rate >= 5% & Min Support >= 5)",
        fontsize=12, fontweight="bold", pad=14
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved Bethesda activation heatmap to {save_path}")


def plot_bethesda_heatmap(
    df_metrics: pd.DataFrame,
    sae_type: str,
    save_path: str,
    top_n_concepts: int = 25,
    heatmap_metric: str = "margin_grad_contrib",
):
    """
    Generates the primary Bethesda attribution heatmap.
    When `heatmap_metric` is `margin_grad_contrib` (default) or `grad_contrib`,
    plots the signed causal matrix with diverging `RdBu_r` centered at 0.0 and
    also saves the side-by-side fire-rate-filtered activation heatmap.
    """
    has_causal = (
        heatmap_metric in ("margin_grad_contrib", "grad_contrib")
        and f"{heatmap_metric}_{PRIMARY_CLINICAL_CLASSES[0]}" in df_metrics.columns
    )

    if not has_causal:
        _plot_standardized_activation_heatmap(df_metrics, sae_type, save_path, top_n_concepts=top_n_concepts)
        return

    # Also save side-by-side activation heatmap
    act_save_path = save_path.replace("_bethesda_heatmap.png", "_bethesda_activation_heatmap.png")
    if act_save_path == save_path:
        act_save_path = str(Path(save_path).with_name(f"{sae_type}_bethesda_activation_heatmap.png"))
    _plot_standardized_activation_heatmap(df_metrics, sae_type, act_save_path, top_n_concepts=top_n_concepts)

    eval_classes = [c for c in PRIMARY_CLINICAL_CLASSES if f"{heatmap_metric}_{c}" in df_metrics.columns]
    active_df = df_metrics[(df_metrics["mean_act_all_cells"] + df_metrics["mean_act_bg_exudate"]) > 1e-4].copy()
    if len(active_df) == 0:
        active_df = df_metrics.copy()

    selected_concepts = []
    for c in eval_classes:
        col = f"{heatmap_metric}_{c}"
        valid_c_df = _filter_by_support(active_df, c)
        top_c = valid_c_df.sort_values(by=col, ascending=False)["concept_id"].tolist()
        count = 0
        for cid in top_c:
            if cid not in selected_concepts:
                selected_concepts.append(cid)
                count += 1
            if count >= 3:
                break

    fill_col = "max_margin_grad_contrib" if "max_margin_grad_contrib" in active_df.columns else "max_selectivity"
    for cid in active_df.sort_values(by=fill_col, ascending=False)["concept_id"].tolist():
        if cid not in selected_concepts:
            selected_concepts.append(cid)
        if len(selected_concepts) >= top_n_concepts:
            break
    selected_concepts = selected_concepts[:top_n_concepts]

    matrix = np.zeros((len(eval_classes), len(selected_concepts)), dtype=np.float32)
    for j_idx, cid in enumerate(selected_concepts):
        row = df_metrics.loc[df_metrics["concept_id"] == cid].iloc[0]
        for i_idx, c in enumerate(eval_classes):
            matrix[i_idx, j_idx] = float(row[f"{heatmap_metric}_{c}"])

    vmax = max(0.05, float(np.percentile(np.abs(matrix), 98)))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(max(14, len(selected_concepts) * 0.58), 7.2), dpi=300)
    im = ax.imshow(matrix, cmap=plt.cm.RdBu_r, norm=norm, aspect="auto")

    ax.set_xticks(np.arange(len(selected_concepts)))
    top_col = "top_causal_class" if "top_causal_class" in df_metrics.columns else "top_bethesda_class"
    col_labels = [
        f"C{cid}\n({df_metrics.loc[df_metrics['concept_id'] == cid, top_col].values[0]})"
        for cid in selected_concepts
    ]
    ax.set_xticklabels(col_labels, fontsize=8, rotation=45, ha="right", fontweight="medium")
    ax.set_yticks(np.arange(len(eval_classes)))
    ax.set_yticklabels(eval_classes, fontsize=10, fontweight="bold")

    for i in range(len(eval_classes)):
        for j in range(len(selected_concepts)):
            val = matrix[i, j]
            text_color = "white" if abs(val) > (0.55 * vmax) else "black"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", color=text_color, fontsize=7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    metric_label = "Contrastive Margin (Grad x Contrib)" if heatmap_metric == "margin_grad_contrib" else "Gradient x Contribution"
    cbar.set_label(metric_label, fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=8)

    plt.title(
        f"Bethesda Class Causal Attribution Heatmap ({metric_label}): {sae_type}\n"
        f"(Top {len(selected_concepts)} Support-Filtered Concepts | Pro-Class > 0 Red, Anti-Class < 0 Blue)",
        fontsize=12, fontweight="bold", pad=14
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved Bethesda causal heatmap visualization to {save_path}")


# ==============================================================================
# Visualization 2: Top Concept Image Crops (+ RoI Concept HiResCAM) Per Class
# ==============================================================================

def plot_top_concepts_per_class(
    cell_records: List[Dict[str, Any]],
    df_metrics: pd.DataFrame,
    sae_type: str,
    save_path: str,
    top_k_cells: int = 6,
    crop_size: int = 96,
    sam3_model: Optional[nn.Module] = None,
    sae_model: Optional[nn.Module] = None,
    is_bsf: bool = False,
    meta: Optional[Dict[str, Any]] = None,
):
    """
    For each Bethesda class, finds the #1 most selective/causal support-filtered concept
    and plots a row of the top 6 highest-activating annotated cells (96x96 RGB crops).
    In `box_head` mode with cached pooled RoIs, also generates a Concept HiResCAM overlay grid.
    """
    eval_classes = [c for c in PRIMARY_CLINICAL_CLASSES if f"selectivity_{c}" in df_metrics.columns]
    eval_classes.append("BG_EXUDATE")

    active_df = df_metrics[(df_metrics["mean_act_all_cells"] + df_metrics["mean_act_bg_exudate"]) > 1e-4].copy()
    if len(active_df) == 0:
        active_df = df_metrics.copy()

    class_top_concepts: Dict[str, Tuple[int, float, str]] = {}
    for c in eval_classes:
        valid_df = _filter_by_support(active_df, c)
        if c != "BG_EXUDATE":
            cell_df = valid_df[valid_df["cell_vs_bg_ratio"] >= 0.8]
            if len(cell_df) > 0:
                valid_df = cell_df
            rank_col = f"margin_grad_contrib_{c}" if f"margin_grad_contrib_{c}" in valid_df.columns else f"selectivity_{c}"
            metric_tag = "Δm" if rank_col.startswith("margin_") else "sel"
        else:
            bg_df = valid_df[valid_df["mean_act_bg_exudate"] > 1e-4]
            if len(bg_df) > 0:
                valid_df = bg_df
            rank_col = "selectivity_BG_EXUDATE"
            metric_tag = "sel"

        if rank_col in valid_df.columns and len(valid_df) > 0:
            sorted_df = valid_df.sort_values(by=rank_col, ascending=False)
            best_concept = int(sorted_df["concept_id"].iloc[0])
            best_val = float(sorted_df[rank_col].iloc[0])
            class_top_concepts[c] = (best_concept, best_val, metric_tag)

    n_rows = len(class_top_concepts)
    half_crop = crop_size // 2
    img_cache: Dict[str, np.ndarray] = {}

    def _get_padded_img(ipath: str) -> np.ndarray:
        if ipath not in img_cache:
            pil_img = Image.open(ipath).convert("RGB")
            img_t = TVF.to_tensor(pil_img)
            img_pad, _, _ = sam3_resize_longest_side_and_pad_square(img_t, target_size=1008)
            img_cache[ipath] = img_pad.permute(1, 2, 0).numpy()
        return img_cache[ipath]

    pooled_rois = meta.get("pooled_rois") if meta is not None else None
    can_hirescam = (
        meta is not None
        and meta.get("target_layer") == "box_head"
        and pooled_rois is not None
        and sam3_model is not None
        and sae_model is not None
    )

    modes_to_render = [("clean", save_path)]
    if can_hirescam:
        hires_path = save_path.replace("_top_concepts_per_bethesda_class.png", "_top_concepts_hirescam_per_bethesda_class.png")
        if hires_path == save_path:
            hires_path = str(Path(save_path).with_name(f"{sae_type}_top_concepts_hirescam_per_bethesda_class.png"))
        modes_to_render.append(("hirescam", hires_path))

    for render_mode, out_path in modes_to_render:
        fig, axes = plt.subplots(n_rows, top_k_cells, figsize=(top_k_cells * 2.5, n_rows * 2.5), dpi=250)
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        for row_idx, (c, (cid, best_val, m_tag)) in enumerate(class_top_concepts.items()):
            if c == "BG_EXUDATE":
                matching_cells = [r for r in cell_records if not r["is_cell"]]
            else:
                matching_cells = [r for r in cell_records if r["is_cell"] and r["class_name"] == c]

            if not matching_cells:
                for col_idx in range(top_k_cells):
                    axes[row_idx, col_idx].axis("off")
                axes[row_idx, 0].set_ylabel(f"{c}\nNo cells", fontsize=9, fontweight="bold")
                continue

            matching_cells.sort(key=lambda r: float(r["pooled_activation"][cid]), reverse=True)
            top_cells = matching_cells[:top_k_cells]

            for col_idx in range(top_k_cells):
                ax = axes[row_idx, col_idx]
                if col_idx < len(top_cells):
                    cell = top_cells[col_idx]
                    act_val = float(cell["pooled_activation"][cid])
                    img_np = _get_padded_img(cell["image_path"])
                    cx, cy = int(cell["cx_pad"]), int(cell["cy_pad"])

                    y1 = max(0, cy - half_crop)
                    y2 = min(1008, cy + half_crop)
                    x1 = max(0, cx - half_crop)
                    x2 = min(1008, cx + half_crop)

                    crop = img_np[y1:y2, x1:x2]
                    ax.imshow(crop)

                    if render_mode == "hirescam" and "roi_cache_idx" in cell:
                        roi_idx = int(cell["roi_cache_idx"])
                        sal_11 = compute_concept_roi_hirescam(
                            sam3_model=sam3_model,
                            sae_model=sae_model,
                            pooled_roi=pooled_rois[roi_idx:roi_idx + 1],
                            concept_ids=cid,
                            is_bsf=is_bsf,
                            mode="hirescam",
                        )  # (11, 11)
                        bw = max(4, int(round(cell["x2_pad"] - cell["x1_pad"])))
                        bh = max(4, int(round(cell["y2_pad"] - cell["y1_pad"])))
                        sal_up = F.interpolate(
                            sal_11.unsqueeze(0).unsqueeze(0), size=(bh, bw), mode="bilinear", align_corners=False
                        )[0, 0].numpy()

                        canvas = np.zeros((crop.shape[0], crop.shape[1]), dtype=np.float32)
                        bx_i = int(round(cell["x1_pad"] - x1))
                        by_i = int(round(cell["y1_pad"] - y1))
                        dst_y1 = max(0, by_i)
                        dst_x1 = max(0, bx_i)
                        dst_y2 = min(crop.shape[0], by_i + bh)
                        dst_x2 = min(crop.shape[1], bx_i + bw)
                        src_y1 = dst_y1 - by_i
                        src_x1 = dst_x1 - bx_i
                        src_y2 = src_y1 + (dst_y2 - dst_y1)
                        src_x2 = src_x1 + (dst_x2 - dst_x1)
                        if dst_y2 > dst_y1 and dst_x2 > dst_x1:
                            canvas[dst_y1:dst_y2, dst_x1:dst_x2] = sal_up[src_y1:src_y2, src_x1:src_x2]
                        ax.imshow(canvas, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)

                    box_color = BETHESDA_COLORS.get(c, "#00ff00")
                    if cell["is_cell"]:
                        w_box = cell["x2_pad"] - cell["x1_pad"]
                        h_box = cell["y2_pad"] - cell["y1_pad"]
                        bx = cell["x1_pad"] - x1
                        by = cell["y1_pad"] - y1
                        rect = patches.Rectangle(
                            (bx, by), w_box, h_box,
                            linewidth=1.8, edgecolor=box_color, facecolor="none"
                        )
                        ax.add_patch(rect)
                    else:
                        ax.plot([cx - x1], [cy - y1], marker="x", color=box_color, markersize=8, markeredgewidth=2)

                    ax.set_title(f"Act: {act_val:.2f}", fontsize=8, fontweight="bold")
                else:
                    ax.imshow(np.zeros((crop_size, crop_size, 3)))
                    ax.set_title("N/A", fontsize=8)

                ax.set_xticks([])
                ax.set_yticks([])

                if col_idx == 0:
                    suffix = f"{best_val:+.2f} {m_tag}" if m_tag == "Δm" else f"{best_val:.1f}x {m_tag}"
                    ax.set_ylabel(
                        f"{c}\nC{cid}\n({suffix})",
                        fontsize=9, fontweight="bold", rotation=0, labelpad=48, va="center"
                    )

        title_mode = "Concept RoI HiResCAM Overlays" if render_mode == "hirescam" else "Top-Activating Cells"
        plt.suptitle(
            f"{title_mode} per Bethesda Class ({sae_type})\n"
            f"({crop_size}x{crop_size} Patches Centered on Ground-Truth Coordinates)",
            fontsize=12, fontweight="bold", y=0.995
        )
        plt.tight_layout()
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()
        print(f"[INFO] Saved {render_mode} top concepts per Bethesda class visualization to {out_path}")


# ==============================================================================
# Visualization 3: Squamous Dysplasia Manifold Projections (PCA + Causal Axis)
# ==============================================================================

def _plot_single_manifold_figure(
    cell_records: List[Dict[str, Any]],
    df_metrics: pd.DataFrame,
    target_blocks: List[int],
    save_path: str,
    sae_type: str,
    mode: str = "pca",
    dysplasia_readout_vecs: Optional[np.ndarray] = None,
):
    """
    Renders a 2x2 manifold figure fitted strictly on squamous progression classes
    (NILM -> ASC-US -> LSIL -> ASC-H -> HSIL -> SCC), with trajectory arrows and 1-SE error bars.
    - mode == 'pca': Squamous-only PC1 vs PC2.
    - mode == 'causal': X = projection onto normalized v_dys = D_g(w_SCC - w_NILM) (or 1st LDA axis on fpn),
                        Y = top orthogonal principal axis of residual (I - v_dys v_dys^T) z_g.
    """
    from scipy.stats import spearmanr

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.5), dpi=300)
    axes = axes.flatten()

    squamous_grade_map = {cls_n: i for i, cls_n in enumerate(SQUAMOUS_ORDER)}
    non_squamous_ref = ["ENDOCERVICAL", "INFL"]

    for idx, block_id in enumerate(target_blocks[:4]):
        ax = axes[idx]

        sq_coords, sq_labels = [], []
        ref_coords, ref_labels = [], []

        for rec in cell_records:
            if not rec["is_cell"] or rec["subspace_coords"] is None:
                continue
            if rec["pooled_activation"][block_id] <= 1e-5:
                continue
            cls_name = rec["class_name"]
            vec4 = rec["subspace_coords"][block_id]
            if cls_name in squamous_grade_map:
                sq_coords.append(vec4)
                sq_labels.append(cls_name)
            elif cls_name in non_squamous_ref:
                ref_coords.append(vec4)
                ref_labels.append(cls_name)

        if len(sq_coords) < 10:
            ax.text(0.5, 0.5, f"Block C{block_id}: Insufficient active squamous cells ({len(sq_coords)})",
                    ha="center", va="center", transform=ax.transAxes)
            continue

        X_sq = np.asarray(sq_coords, dtype=np.float64)
        labels_sq = np.asarray(sq_labels)
        mean_sq = X_sq.mean(axis=0, keepdims=True)
        X_sq_cent = X_sq - mean_sq

        if mode == "causal":
            v_x = None
            x_label_str = "Causal Dysplasia Axis (D_g (w_SCC - w_NILM))"
            if dysplasia_readout_vecs is not None and np.linalg.norm(dysplasia_readout_vecs[block_id]) > 1e-8:
                v_x = dysplasia_readout_vecs[block_id].astype(np.float64)
                v_x = v_x / np.linalg.norm(v_x)
            else:
                # FPN fallback: 1st LDA axis on squamous grades
                try:
                    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
                    y_num = np.array([squamous_grade_map[c] for c in labels_sq])
                    if len(np.unique(y_num)) >= 2:
                        lda = LinearDiscriminantAnalysis(n_components=1)
                        lda.fit(X_sq_cent, y_num)
                        v_x = lda.scalings_[:, 0]
                        v_x = v_x / max(1e-8, np.linalg.norm(v_x))
                        x_label_str = "Squamous Progression Axis (LDA-1)"
                except Exception:
                    v_x = None

            if v_x is None:
                _, _, Vt = np.linalg.svd(X_sq_cent, full_matrices=False)
                v_x = Vt[0]
                x_label_str = "Principal Axis 1 (PC1)"

            # Align sign so SCC mean >= NILM mean along X
            nilm_m = (labels_sq == "NILM")
            scc_m = (labels_sq == "SCC")
            if nilm_m.any() and scc_m.any():
                if (X_sq_cent[scc_m] @ v_x).mean() < (X_sq_cent[nilm_m] @ v_x).mean():
                    v_x = -v_x
                    x_label_str = f"-1 * {x_label_str} [sign-aligned]"

            # Residual orthogonal to v_x
            proj_x = X_sq_cent @ v_x
            X_res = X_sq_cent - np.outer(proj_x, v_x)
            _, _, Vt_res = np.linalg.svd(X_res, full_matrices=False)
            v_y = Vt_res[0]
            proj_y = X_res @ v_y
            coords_2d = np.column_stack([proj_x, proj_y])
            y_label_str = "Top Orthogonal Residual Axis"
            axis_sub = "Causal Axis vs. Orthogonal Residual"
        else:
            _, S, Vt = np.linalg.svd(X_sq_cent, full_matrices=False)
            v_x, v_y = Vt[0], Vt[1]
            # Align PC1 sign with squamous progression
            nilm_m = (labels_sq == "NILM")
            scc_m = (labels_sq == "SCC")
            if nilm_m.any() and scc_m.any():
                if (X_sq_cent[scc_m] @ v_x).mean() < (X_sq_cent[nilm_m] @ v_x).mean():
                    v_x = -v_x
            coords_2d = np.column_stack([X_sq_cent @ v_x, X_sq_cent @ v_y])
            var_exp = (S ** 2) / np.maximum(np.sum(S ** 2), 1e-12) * 100.0
            x_label_str = f"Squamous Principal Axis 1 ({var_exp[0]:.1f}% var)"
            y_label_str = f"Squamous Principal Axis 2 ({var_exp[1]:.1f}% var)"
            axis_sub = f"PC1 ({var_exp[0]:.1f}% var) vs PC2 ({var_exp[1]:.1f}% var)"

        # Spearman correlation between ordinal grade (0..5) and X
        y_grades = np.array([squamous_grade_map[c] for c in labels_sq], dtype=np.float64)
        rho_val = 0.0
        if len(np.unique(y_grades)) >= 2:
            r_res = spearmanr(y_grades, coords_2d[:, 0])
            r_stat = float(r_res.statistic) if hasattr(r_res, "statistic") else float(r_res[0])
            if not np.isnan(r_stat):
                rho_val = r_stat

        ordered_centroids: List[Tuple[str, np.ndarray]] = []
        for c in SQUAMOUS_ORDER:
            c_mask = (labels_sq == c)
            if not c_mask.any():
                continue
            n_c = int(c_mask.sum())
            color = BETHESDA_COLORS.get(c, "#333333")
            pts = coords_2d[c_mask]
            ax.scatter(
                pts[:, 0], pts[:, 1],
                c=color, label=f"{c} (n={n_c})",
                alpha=0.55, s=26, edgecolors="none"
            )
            centroid = pts.mean(axis=0)
            se = pts.std(axis=0) / np.sqrt(max(1, n_c)) if n_c > 1 else np.zeros(2)
            ax.errorbar(
                centroid[0], centroid[1], xerr=se[0], yerr=se[1],
                fmt="none", ecolor="black", elinewidth=1.4, capsize=3, zorder=5
            )
            ax.scatter(
                centroid[0], centroid[1],
                c=color, s=165, marker="*",
                edgecolors="black", linewidth=1.4, zorder=6
            )
            ordered_centroids.append((c, centroid))

        # Directional progression trajectory arrows across squamous centroids
        for k_c in range(len(ordered_centroids) - 1):
            _, p_from = ordered_centroids[k_c]
            _, p_to = ordered_centroids[k_c + 1]
            ax.annotate(
                "", xy=(p_to[0], p_to[1]), xytext=(p_from[0], p_from[1]),
                arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.8, alpha=0.8, shrinkA=6, shrinkB=6),
                zorder=7
            )

        y_span = max(1e-4, float(coords_2d[:, 1].max() - coords_2d[:, 1].min()))
        for c, centroid in ordered_centroids:
            ax.text(
                centroid[0], centroid[1] + 0.055 * y_span,
                c, fontsize=8.5, fontweight="bold", ha="center", va="bottom",
                color="black", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, edgecolor="gray", lw=0.5),
                zorder=8
            )

        # Plot non-squamous centroids as muted hollow reference markers (excluded from axis fit)
        if ref_coords:
            X_ref = np.asarray(ref_coords, dtype=np.float64) - mean_sq
            labels_ref = np.asarray(ref_labels)
            if mode == "causal":
                ref_x = X_ref @ v_x
                ref_res = X_ref - np.outer(ref_x, v_x)
                ref_2d = np.column_stack([ref_x, ref_res @ v_y])
            else:
                ref_2d = np.column_stack([X_ref @ v_x, X_ref @ v_y])

            for r_cls, r_marker in [("ENDOCERVICAL", "D"), ("INFL", "s")]:
                rmask = (labels_ref == r_cls)
                if not rmask.any():
                    continue
                rcent = ref_2d[rmask].mean(axis=0)
                rcol = BETHESDA_COLORS.get(r_cls, "#7f7f7f")
                ax.scatter(
                    rcent[0], rcent[1], s=110, marker=r_marker,
                    facecolors="none", edgecolors=rcol, linewidths=2.0,
                    label=f"{r_cls} centroid (n={int(rmask.sum())}, ref)", zorder=5
                )

        cell_bg_ratio = float(df_metrics.loc[df_metrics["concept_id"] == block_id, "cell_vs_bg_ratio"].values[0])
        ax.set_title(
            f"Block C{block_id} (Cell/BG: {cell_bg_ratio:.1f}x | Spearman ρ={rho_val:+.3f})\n{axis_sub}",
            fontsize=10.5, fontweight="bold"
        )
        ax.set_xlabel(x_label_str, fontsize=9, fontweight="bold")
        ax.set_ylabel(y_label_str, fontsize=9, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.85, ncol=2)

    mode_title = "Exact Faster R-CNN Dysplasia Readout Axis" if mode == "causal" else "Squamous-Only 2D PCA"
    plt.suptitle(
        f"{sae_type} 4D Subspace Squamous Dysplasia Manifolds ({mode_title})\n"
        "(Fitted Strictly on Squamous Progression: NILM → ASC-US → LSIL → ASC-H → HSIL → SCC, Centroid ± 1 SE)",
        fontsize=12.5, fontweight="bold", y=0.99
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved Dysplasia Manifold ({mode}) visualization to {save_path}")


def plot_bsf_dysplasia_manifold_projection(
    cell_records: List[Dict[str, Any]],
    df_metrics: pd.DataFrame,
    save_path: str,
    target_blocks: Optional[List[int]] = None,
    df_probe: Optional[pd.DataFrame] = None,
    sae_type: str = "GrassmannianBSF",
    dysplasia_readout_vecs: Optional[np.ndarray] = None,
):
    """
    Selects the Top 4 blocks from `df_probe` (by highest cv_macro_f1_full4d / rank_score)
    and produces both complementary 2x2 squamous progression figures:
      1. {sae_type}_dysplasia_manifold_pca.png
      2. {sae_type}_dysplasia_manifold_causal_axis.png
    """
    if target_blocks is None:
        if df_probe is not None and len(df_probe) > 0:
            sort_col = "cv_macro_f1_full4d" if "cv_macro_f1_full4d" in df_probe.columns else "cv_macro_f1_mean"
            target_blocks = df_probe.sort_values(by=sort_col, ascending=False)["block_id"].astype(int).tolist()[:4]
        else:
            df_valid = df_metrics.copy()
            if "active_cells_total" in df_valid.columns:
                sub = df_valid[(df_valid["active_cells_total"] >= 50) & (df_valid["cell_vs_bg_ratio"] >= 2.0)]
                if len(sub) >= 4:
                    df_valid = sub
            if "dysplasia_readout_norm" in df_valid.columns:
                df_valid["manifold_score"] = df_valid["dysplasia_readout_norm"]
            else:
                df_valid["manifold_score"] = df_valid["cell_vs_bg_ratio"]
            target_blocks = df_valid.sort_values(by="manifold_score", ascending=False)["concept_id"].astype(int).tolist()[:4]

    out_dir = Path(save_path).parent
    pca_path = str(out_dir / f"{sae_type}_dysplasia_manifold_pca.png")
    causal_path = str(out_dir / f"{sae_type}_dysplasia_manifold_causal_axis.png")

    _plot_single_manifold_figure(
        cell_records=cell_records,
        df_metrics=df_metrics,
        target_blocks=target_blocks,
        save_path=pca_path,
        sae_type=sae_type,
        mode="pca",
        dysplasia_readout_vecs=dysplasia_readout_vecs,
    )
    _plot_single_manifold_figure(
        cell_records=cell_records,
        df_metrics=df_metrics,
        target_blocks=target_blocks,
        save_path=causal_path,
        sae_type=sae_type,
        mode="causal",
        dysplasia_readout_vecs=dysplasia_readout_vecs,
    )


# ==============================================================================
# Main Orchestrator
# ==============================================================================

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Bethesda Concept Attribution Pipeline on {device} ===")

    target_layer = getattr(args, "target_layer", "box_head")
    if target_layer == "box_head":
        input_dim = 1024
        if args.checkpoint_dir == "./interpretability_analysis/checkpoints":
            args.checkpoint_dir = "./interpretability_analysis/checkpoints_box_head"
        if args.save_dir == "./interpretability_analysis/bethesda_attribution":
            args.save_dir = "./interpretability_analysis/bethesda_attribution_box_head"
    else:
        input_dim = 256

    # 1. Output directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 2. Auto-discover annotations
    annotation_files = find_annotations_files(args.annotations_path, args.base_image_dir)
    print(f"[INFO] Discovered annotation files: {annotation_files}")
    annotations_by_img, annotations_df = load_all_annotations(annotation_files)
    class_to_logit_idx = _build_class_to_logit_idx(annotations_df)

    # 3. Auto-discover image directory
    image_dir = find_image_directory(args.base_image_dir)
    print(f"[INFO] Discovered image root directory: {image_dir}")

    # 4. Load dataset splits
    train_paths, val_paths, test_paths = get_data_splits(image_dir)
    print(f"[INFO] Splits: {len(train_paths)} train, {len(val_paths)} val, {len(test_paths)} test")

    # Select evaluation images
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

    # Filter images that exist in annotations_by_img
    annotated_eval_paths = []
    for p in candidate_paths:
        fname = os.path.basename(p)
        base_no_ext = os.path.splitext(fname)[0].lower()
        if fname in annotations_by_img or any(os.path.splitext(k)[0].lower() == base_no_ext for k in annotations_by_img):
            annotated_eval_paths.append(p)

    # If no images matched split, fallback to all images that have annotations
    if not annotated_eval_paths:
        print("[WARNING] No images in chosen split matched annotations. Searching entire image directory for annotated files...")
        all_imgs = [str(f) for ext in ("*.png", "*.jpg") for f in Path(image_dir).rglob(ext)]
        for p in all_imgs:
            fname = os.path.basename(p)
            base_no_ext = os.path.splitext(fname)[0].lower()
            if fname in annotations_by_img or any(os.path.splitext(k)[0].lower() == base_no_ext for k in annotations_by_img):
                annotated_eval_paths.append(p)

    # Deduplicate
    seen_paths = set()
    eval_image_paths = []
    for p in annotated_eval_paths:
        if p not in seen_paths:
            seen_paths.add(p)
            eval_image_paths.append(p)

    if args.max_images and len(eval_image_paths) > args.max_images:
        print(f"[INFO] Limiting evaluation to {args.max_images} images (from {len(eval_image_paths)})")
        eval_image_paths = eval_image_paths[:args.max_images]

    print(f"[INFO] Total annotated images to evaluate ({args.split}): {len(eval_image_paths)}")
    if not eval_image_paths:
        raise RuntimeError("No annotated images found for evaluation.")

    eval_dataset = AnnotatedImageDataset(eval_image_paths, target_size=1008)
    num_workers = 0 if os.name == "nt" else 2
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)

    # 5. Load SAM3 Faster R-CNN Model
    sam3_model = load_sam3_rcnn(args.weight_checkpoint, device)

    # 6. Iterate through SAE types
    for sae_type in args.sae_types:
        print(f"\n{'='*70}\n[PROCESSING] Evaluating Model: {sae_type}\n{'='*70}")

        # Build SAE and load checkpoint (auto-inferred dims)
        sae_model, is_bsf, num_concepts = build_and_load_sae(
            sae_type=sae_type,
            checkpoint_dir=args.checkpoint_dir,
            device=device,
            input_dim=input_dim,
            expansion_factor=args.expansion_factor,
            k=args.k,
            block_size=args.block_size
        )

        # Extract Cell Activations (+ pooled RoIs in box_head mode)
        cell_records, meta = extract_cell_activations(
            sam3_model=sam3_model,
            sae_model=sae_model,
            dataloader=eval_loader,
            annotations_by_img=annotations_by_img,
            is_bsf=is_bsf,
            num_concepts=num_concepts,
            device=device,
            target_layer=target_layer,
            fpn_level=getattr(args, "fpn_level", "0"),
        )

        # Compute Bethesda Class Attribution & Causal Metrics
        metrics_csv_path = str(save_dir / f"bethesda_class_enrichment_{sae_type}.csv")
        df_metrics = compute_bethesda_enrichment_metrics(
            cell_records=cell_records,
            num_concepts=num_concepts,
            save_path=metrics_csv_path,
            sam3_model=sam3_model,
            sae_model=sae_model,
            is_bsf=is_bsf,
            target_layer=target_layer,
            class_to_logit_idx=class_to_logit_idx,
            meta=meta,
            device=device,
        )

        # Save per-cell activations summary
        per_cell_meta_path = str(save_dir / f"bethesda_per_cell_metadata_{sae_type}.csv")
        cell_meta_df = pd.DataFrame([
            {
                "image_filename": r["image_filename"],
                "class_name": r["class_name"],
                "is_cell": r["is_cell"],
                "cx_pad": r["cx_pad"],
                "cy_pad": r["cy_pad"],
                "r_grid": r["r_grid"],
                "c_grid": r["c_grid"],
                "top_active_concept": int(np.argmax(r["pooled_activation"])),
                "max_activation": float(np.max(r["pooled_activation"])),
            }
            for r in cell_records
        ])
        cell_meta_df.to_csv(per_cell_meta_path, index=False)
        print(f"[INFO] Saved per-cell attribution metadata to {per_cell_meta_path}")

        # Subspace Linear Probe for BSFs
        df_probe = None
        if is_bsf:
            probe_csv_path = str(save_dir / f"bsf_subspace_probe_{sae_type}.csv")
            df_probe = run_bsf_subspace_probe(
                cell_records,
                df_metrics,
                probe_csv_path,
                top_n_blocks=15,
                dysplasia_readout_vecs=meta.get("dysplasia_readout_vecs"),
            )

        # Visualizations
        # 1. Clustered Bethesda Heatmap
        heatmap_path = str(save_dir / f"{sae_type}_bethesda_heatmap.png")
        plot_bethesda_heatmap(
            df_metrics,
            sae_type,
            heatmap_path,
            top_n_concepts=25,
            heatmap_metric=args.heatmap_metric,
        )

        # 2. Top Concepts Per Bethesda Class Image Crops (+ HiResCAM in box_head mode)
        top_crops_path = str(save_dir / f"{sae_type}_top_concepts_per_bethesda_class.png")
        plot_top_concepts_per_class(
            cell_records,
            df_metrics,
            sae_type,
            top_crops_path,
            top_k_cells=6,
            crop_size=96,
            sam3_model=sam3_model,
            sae_model=sae_model,
            is_bsf=is_bsf,
            meta=meta,
        )

        # 3. Squamous Dysplasia Manifold Projections (PCA + Causal Axis for BSF models)
        if sae_type in ("GrassmannianBSF", "VanillaBSF"):
            manifold_path = str(save_dir / f"{sae_type}_dysplasia_manifold_projection.png")
            plot_bsf_dysplasia_manifold_projection(
                cell_records,
                df_metrics,
                manifold_path,
                df_probe=df_probe,
                sae_type=sae_type,
                dysplasia_readout_vecs=meta.get("dysplasia_readout_vecs"),
            )

    print("\n" + "="*70)
    print(f"✨ Bethesda Concept Attribution Pipeline Successfully Completed! Results saved to {save_dir}")
    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Quantitative Bethesda Clinical Class Attribution Pipeline for SAEs and BSFs on RIVA PAP Smear Dataset."
    )
    parser.add_argument(
        "--sae_types", nargs="+",
        default=["GrassmannianBSF", "OMPSAE", "TopKSAE", "MPSAE", "VanillaBSF", "RATopKSAE"],
        help="List of SAE architectures to evaluate."
    )
    parser.add_argument(
        "--target_layer", type=str, default="box_head", choices=["fpn", "box_head"],
        help="Target architecture layer for interpretability analysis (default: 'box_head')."
    )
    parser.add_argument(
        "--fpn_level", type=str, default="0", choices=["0", "1", "2", "3"],
        help="Target FPN level when --target_layer fpn (default: '0')."
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, default="./interpretability_analysis/checkpoints",
        help="Directory where trained SAE/BSF checkpoints are stored."
    )
    parser.add_argument(
        "--weight_checkpoint", type=str, default="./weights/rcnn_best_anchors/best_checkpoint.pth",
        help="Path to SAM3 Faster R-CNN weights checkpoint."
    )
    parser.add_argument(
        "--base_image_dir", type=str, default="",
        help="Root directory for RIVA images (auto-discovered if empty)."
    )
    parser.add_argument(
        "--annotations_path", type=str, default="",
        help="Path to RIVA annotation CSV file or directory (auto-discovered if empty)."
    )
    parser.add_argument(
        "--k", type=int, default=32,
        help="Sparsity target / top_k used during SAE training."
    )
    parser.add_argument(
        "--expansion_factor", type=float, default=4.0,
        help="Expansion factor fallback used during SAE training."
    )
    parser.add_argument(
        "--block_size", type=int, default=4,
        help="Subspace block size for BSF models."
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Batch size for SAM3 feature extraction."
    )
    parser.add_argument(
        "--save_dir", type=str, default="./interpretability_analysis/bethesda_attribution",
        help="Directory to save attribution CSV metrics and visualization figures."
    )
    parser.add_argument(
        "--max_images", type=int, default=None,
        help="Optional upper limit on number of annotated images to process."
    )
    parser.add_argument(
        "--split", type=str, default="test",
        choices=["test", "val_test", "val", "all", "train"],
        help="Dataset split to evaluate on (default: 'test', the strictly held-out annotated 50%% of val/)."
    )
    parser.add_argument(
        "--heatmap_metric", type=str, default="margin_grad_contrib",
        choices=["margin_grad_contrib", "grad_contrib", "auroc", "selectivity"],
        help="Primary metric for Bethesda attribution heatmap (default: 'margin_grad_contrib')."
    )

    parsed_args = parser.parse_args()
    main(parsed_args)
