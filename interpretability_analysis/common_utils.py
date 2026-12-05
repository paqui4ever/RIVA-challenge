"""
Shared Utilities for SAM3 Faster R-CNN Interpretability Pipeline
==================================================================
Centralizes backbone normalization, checkpoint dimension inference,
Faster R-CNN logit index alignment, decoding dictionary access, and
RoI-level Concept HiResCAM / Grad-CAM for box_head.
"""

from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


# Standardized Bethesda Class Names & Mappings
BETHESDA_ALIASES: Dict[str, str] = {
    "NILM": "NILM",
    "ASCUS": "ASC-US",
    "ASC-US": "ASC-US",
    "LSIL": "LSIL",
    "HSIL": "HSIL",
    "SCC": "SCC",
    "ASCH": "ASC-H",
    "ASC-H": "ASC-H",
    "ENDO": "ENDOCERVICAL",
    "ENDOCERVICAL": "ENDOCERVICAL",
    "INFL": "INFL",
    "INFLAMMATORY": "INFL",
}

CLASS_ID_TO_CANONICAL: Dict[int, str] = {
    0: "NILM",
    1: "ENDOCERVICAL",
    2: "INFL",
    3: "ASC-US",
    4: "LSIL",
    5: "HSIL",
    6: "ASC-H",
    7: "SCC",
}

PRIMARY_CLINICAL_CLASSES: List[str] = [
    "NILM",
    "ASC-US",
    "LSIL",
    "HSIL",
    "SCC",
    "ASC-H",
    "ENDOCERVICAL",
    "INFL",
]

SQUAMOUS_ORDER: List[str] = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC"]

HIGH_GRADE_SET = {"HSIL", "SCC", "ASC-H"}
LOW_GRADE_SET = {"LSIL", "ASC-US"}
NORMAL_SET = {"NILM"}

BETHESDA_COLORS: Dict[str, str] = {
    "NILM": "#2ca02c",         # Forest Green
    "ASC-US": "#d4b106",       # Mustard Gold
    "LSIL": "#ff7f0e",         # Orange
    "HSIL": "#d62728",         # Red
    "SCC": "#7b1fa2",          # Deep Purple
    "ASC-H": "#e377c2",        # Magenta-Pink
    "ENDOCERVICAL": "#17becf", # Cyan-Teal
    "INFL": "#7f7f7f",         # Slate Gray
    "BG_EXUDATE": "#8c564b",   # Brownish Slate
    "HIGH_GRADE": "#d62728",
    "LOW_GRADE": "#ff7f0e",
    "NORMAL": "#2ca02c",
}


def normalize_for_sam3_backbone(sam3_model: nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    """
    Normalizes an image tensor in [0, 1] with Sam3Backbone's image_mean and image_std
    before passing directly into sam3_model.backbone(imgs).
    """
    mean_val = getattr(getattr(sam3_model, "backbone", None), "image_mean", None)
    std_val = getattr(getattr(sam3_model, "backbone", None), "image_std", None)
    if mean_val is None:
        mean_val = [0.5, 0.5, 0.5]
    if std_val is None:
        std_val = [0.5, 0.5, 0.5]
    mean = torch.tensor(mean_val, dtype=imgs.dtype, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(std_val, dtype=imgs.dtype, device=imgs.device).view(1, 3, 1, 1)
    return (imgs - mean) / std


def get_ordered_logit_indices(
    class_names: List[str],
    class_to_logit_idx: Dict[str, int]
) -> List[int]:
    """
    Single source of truth mapping clinical class names (e.g. PRIMARY_CLINICAL_CLASSES)
    to their exact Faster R-CNN cls_score logit indices (1..8).
    """
    ordered_idx: List[int] = []
    for cls_name in class_names:
        if cls_name not in class_to_logit_idx:
            raise KeyError(
                f"Class '{cls_name}' missing from class_to_logit_idx: {class_to_logit_idx}"
            )
        ordered_idx.append(int(class_to_logit_idx[cls_name]))
    return ordered_idx


def infer_sae_dims_from_state_dict(
    sae_type: str,
    state_dict: Dict[str, torch.Tensor],
    input_dim: int,
    block_size: int = 4,
    default_expansion_factor: float = 4.0,
) -> Tuple[int, int]:
    """
    Infers (hidden_dim, n_groups) directly from saved checkpoint tensor shapes
    so mixed-capacity checkpoints (e.g. 16,384-atom 1D SAEs alongside 1,024 x 4D BSFs)
    load cleanly without shape-mismatch errors.
    """
    if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]

    if sae_type == "GrassmannianBSF" and "B_raw" in state_dict:
        b_raw = state_dict["B_raw"]
        n_groups = int(b_raw.shape[0])
        g_size = int(b_raw.shape[2]) if b_raw.ndim >= 3 else block_size
        return n_groups * g_size, n_groups

    if sae_type == "VanillaBSF" and "W_dec" in state_dict:
        hidden_dim = int(state_dict["W_dec"].shape[0])
        n_groups = max(1, hidden_dim // max(1, block_size))
        return hidden_dim, n_groups

    # Check common 1D SAE & dictionary keys
    for key in (
        "dictionary._weights",
        "dictionary.Relax",
        "dictionary.W",
        "encoder.final_block.0.weight",
        "encoder.weight",
        "W_dec",
    ):
        if key in state_dict and hasattr(state_dict[key], "shape") and len(state_dict[key].shape) >= 2:
            hidden_dim = int(state_dict[key].shape[0])
            n_groups = max(1, hidden_dim // max(1, block_size))
            return hidden_dim, n_groups

    if "decoder.weight" in state_dict and hasattr(state_dict["decoder.weight"], "shape"):
        hidden_dim = int(state_dict["decoder.weight"].shape[1])
        n_groups = max(1, hidden_dim // max(1, block_size))
        return hidden_dim, n_groups

    hidden_dim = int(input_dim * default_expansion_factor)
    n_groups = max(1, hidden_dim // max(1, block_size))
    return hidden_dim, n_groups


def infer_ratopk_points_from_state_dict(
    state_dict: Optional[Dict[str, torch.Tensor]],
    fallback_points: torch.Tensor,
) -> torch.Tensor:
    """
    Aligns RATopKSAE anchor points tensor with checkpoint shapes if present.
    """
    if state_dict is not None:
        if "dictionary.C" in state_dict:
            return state_dict["dictionary.C"].detach().clone().float()
        if "dictionary.W" in state_dict:
            n_pts = int(state_dict["dictionary.W"].shape[1])
            if fallback_points.shape[0] != n_pts:
                if fallback_points.shape[0] > n_pts:
                    return fallback_points[:n_pts].clone().float()
                reps = (n_pts + fallback_points.shape[0] - 1) // fallback_points.shape[0]
                return fallback_points.repeat(reps, 1)[:n_pts].clone().float()
    return fallback_points.float()


def get_decoding_dictionary(sae_model: nn.Module) -> torch.Tensor:
    """
    Returns the exact unnormalized decoding matrix D of shape (num_concepts, input_dim)
    used by `sae_model.decode(z)`.
    Important for RATopKSAE where `sae_model.get_dictionary()` normalizes atoms,
    while `sae_model.dictionary.get_dictionary()` includes the learned multiplier.
    """
    if hasattr(sae_model, "dictionary") and hasattr(sae_model.dictionary, "get_dictionary"):
        return sae_model.dictionary.get_dictionary().detach()
    if hasattr(sae_model, "get_dictionary") and callable(sae_model.get_dictionary):
        return sae_model.get_dictionary().detach()
    if hasattr(sae_model, "decoder_atoms") and callable(sae_model.decoder_atoms):
        return sae_model.decoder_atoms().detach()
    if hasattr(sae_model, "W_dec"):
        return sae_model.W_dec.detach()
    raise AttributeError(f"Could not extract decoding dictionary from {type(sae_model).__name__}")


def compute_concept_roi_hirescam(
    sam3_model: nn.Module,
    sae_model: nn.Module,
    pooled_roi: torch.Tensor,
    concept_ids: Union[int, Iterable[int]],
    is_bsf: bool,
    mode: str = "hirescam",
) -> torch.Tensor:
    """
    Computes RoI-level Concept HiResCAM (or Grad-CAM) on an 11x11 pooled RoI
    for `box_head` concepts.

    Parameters
    ----------
    sam3_model : nn.Module
        SAM3 Faster R-CNN detector in eval mode.
    sae_model : nn.Module
        Trained 1D SAE or BSF model in eval mode.
    pooled_roi : torch.Tensor
        Pooled RoI tensor of shape (1, 256, 11, 11) or (256, 11, 11).
    concept_ids : int or Iterable[int]
        Target concept index or sequence of concept indices.
    is_bsf : bool
        Whether sae_model is a Block-Sparse Featurizer.
    mode : str
        "hirescam" (elementwise ReLU(sum_k G_{k,i,j} * A_{k,i,j}), default)
        or "gradcam" (spatial-mean alpha_k * A_{k,i,j}).

    Returns
    -------
    torch.Tensor
        Normalized saliency map in [0, 1] of shape (11, 11) if a single int
        was passed, or (len(concept_ids), 11, 11) otherwise.
    """
    if mode not in ("hirescam", "gradcam"):
        raise ValueError(f"Unsupported mode '{mode}'; expected 'hirescam' or 'gradcam'.")

    sam3_model.eval()
    sae_model.eval()

    single_input = isinstance(concept_ids, (int, np.integer))
    cids = [int(concept_ids)] if single_input else [int(c) for c in concept_ids]
    if len(cids) == 0:
        return torch.zeros((0, 11, 11), dtype=torch.float32)

    if pooled_roi.dim() == 3:
        pooled_roi = pooled_roi.unsqueeze(0)

    device = next(sam3_model.parameters()).device
    A = pooled_roi.to(device).float().detach().clone().requires_grad_(True)

    with torch.enable_grad():
        x = sam3_model.roi_heads.box_head(A)  # (1, 1024)

        if is_bsf:
            z_blk = sae_model.encode_blocks(x)  # (1, G, group_size)
            scores_vec = z_blk[0].norm(dim=-1)  # (G,)
        else:
            _, z, _ = sae_model(x)
            scores_vec = z[0]  # (C,)
            z_blk = None

        maps: List[torch.Tensor] = []
        A0 = A.detach()[0]  # (256, 11, 11)

        for idx, cid in enumerate(cids):
            s_c = scores_vec[cid]
            if not s_c.requires_grad:
                # Non-differentiable encoder fallback (e.g. OMPSAE wrapped in torch.no_grad())
                if is_bsf:
                    atoms = sae_model.atoms().detach()
                    u_c = z_blk[0, cid].detach() @ atoms[cid]
                else:
                    D = get_decoding_dictionary(sae_model).detach()
                    u_c = D[cid]
                u_hat = u_c / (u_c.norm(p=2) + 1e-8)
                s_c = torch.dot(x[0], u_hat)

            grad_A = torch.autograd.grad(
                s_c,
                A,
                retain_graph=(idx < len(cids) - 1),
                allow_unused=False,
            )[0][0]  # (256, 11, 11)

            if mode == "gradcam":
                alpha = grad_A.mean(dim=(1, 2), keepdim=True)
                sal = torch.relu((alpha * A0).sum(dim=0))
            else:
                sal = torch.relu((grad_A * A0).sum(dim=0))

            s_max = sal.max()
            s_min = sal.min()
            if (s_max - s_min) > 1e-8:
                sal = (sal - s_min) / (s_max - s_min)
            elif s_max > 1e-8:
                sal = sal / s_max
            else:
                sal = torch.zeros_like(sal)

            maps.append(sal.detach().cpu())

    stacked = torch.stack(maps, dim=0)
    return stacked[0] if single_input else stacked
