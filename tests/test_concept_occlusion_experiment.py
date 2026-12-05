import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Add project root and interpretability_analysis to sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
interp_dir = os.path.join(root_dir, "interpretability_analysis")
if interp_dir not in sys.path:
    sys.path.insert(0, interp_dir)

from interpretability_analysis.common_utils import (
    compute_concept_roi_hirescam,
    get_ordered_logit_indices,
)
from interpretability_analysis.concept_occlusion_experiment import (
    build_class_logit_mappings,
    compute_single_concept_causal_attribution,
    compute_cumulative_occlusion_curves,
    summarize_cross_model_faithfulness,
    plot_causal_attribution_heatmap,
    plot_cumulative_occlusion_curves,
    plot_qualitative_occlusion_panels,
    PRIMARY_CLINICAL_CLASSES,
    OCCLUSION_BUDGETS,
)


class _MockBoxHead(nn.Module):
    def __init__(self, in_ch=256, out_dim=1024):
        super().__init__()
        self.fc = nn.Linear(in_ch * 11 * 11, out_dim)

    def forward(self, x):
        return torch.relu(self.fc(x.flatten(1)))


class _MockBoxPredictor(nn.Module):
    def __init__(self, input_dim=1024):
        super().__init__()
        self.cls_score = nn.Linear(input_dim, 9)


class _MockRoiHeads(nn.Module):
    def __init__(self, input_dim=1024):
        super().__init__()
        self.box_predictor = _MockBoxPredictor(input_dim)
        self.box_head = _MockBoxHead(256, input_dim)


class _MockSAM3(nn.Module):
    def __init__(self, input_dim=1024):
        super().__init__()
        self.roi_heads = _MockRoiHeads(input_dim)


class _Mock1DSAE(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=16, no_grad_encode=False):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.W_dec = nn.Parameter(torch.randn(hidden_dim, input_dim) * 0.1)
        self.no_grad_encode = no_grad_encode

    def get_dictionary(self):
        return self.W_dec

    def forward(self, x):
        if self.no_grad_encode:
            with torch.no_grad():
                z = torch.relu(self.encoder(x))
                x_hat = z @ self.W_dec
            return None, z, x_hat
        z = torch.relu(self.encoder(x))
        x_hat = z @ self.W_dec
        return None, z, x_hat


def test_class_logit_mappings():
    print("Testing Section B: Exact Faster R-CNN Class-to-Logit Index Mapping...")
    df_ann = pd.DataFrame([
        {"canonical_class": "NILM", "orig_class": 0},
        {"canonical_class": "ENDOCERVICAL", "orig_class": 1},
        {"canonical_class": "INFL", "orig_class": 2},
        {"canonical_class": "ASC-US", "orig_class": 3},
        {"canonical_class": "LSIL", "orig_class": 4},
        {"canonical_class": "HSIL", "orig_class": 5},
        {"canonical_class": "ASC-H", "orig_class": 6},
        {"canonical_class": "SCC", "orig_class": 7},
    ])
    class_to_logit_idx, logit_idx_to_class = build_class_logit_mappings(df_ann)

    assert logit_idx_to_class[0] == "BACKGROUND"
    for cls_name in PRIMARY_CLINICAL_CLASSES:
        idx = class_to_logit_idx[cls_name]
        assert 1 <= idx <= 8
        assert logit_idx_to_class[idx] == cls_name

    ordered = get_ordered_logit_indices(PRIMARY_CLINICAL_CLASSES, class_to_logit_idx)
    assert [logit_idx_to_class[i] for i in ordered] == PRIMARY_CLINICAL_CLASSES
    assert class_to_logit_idx["NILM"] == 1
    assert class_to_logit_idx["HSIL"] == 6
    assert class_to_logit_idx["SCC"] == 8
    print("Class-to-logit index mapping test passed!")


def test_single_and_cumulative_occlusion_math():
    print("Testing Section D & E: Single-concept (zero + mean) and cumulative occlusion math...")
    device = torch.device("cpu")
    class_to_logit_idx, logit_idx_to_class = build_class_logit_mappings()

    num_cells = 40
    num_concepts = 16
    input_dim = 1024

    np.random.seed(42)
    torch.manual_seed(42)

    metadata = []
    for i in range(num_cells):
        c_name = PRIMARY_CLINICAL_CLASSES[i % len(PRIMARY_CLINICAL_CLASSES)]
        metadata.append({
            "cell_idx": i,
            "image_path": f"dummy_{i}.png",
            "image_filename": f"dummy_{i}.png",
            "class_name": c_name,
            "orig_class": class_to_logit_idx[c_name] - 1,
            "logit_idx": class_to_logit_idx[c_name],
            "x1_pad": 450.0, "y1_pad": 450.0, "x2_pad": 550.0, "y2_pad": 550.0,
            "cx_pad": 500.0, "cy_pad": 500.0, "w_pad": 100.0, "h_pad": 100.0,
        })

    mock_sam3 = _MockSAM3(input_dim)
    mock_sae = _Mock1DSAE(input_dim, num_concepts)

    W_cls = mock_sam3.roi_heads.box_predictor.cls_score.weight.detach()
    D = mock_sae.get_dictionary().detach().clone()

    # Align Concept 2 directly with HSIL readout weight
    hsil_idx = class_to_logit_idx["HSIL"]
    D[2] = W_cls[hsil_idx] / (W_cls[hsil_idx].norm() + 1e-8)

    z_act = torch.relu(torch.randn(num_cells, num_concepts) * 0.2)
    for i, meta in enumerate(metadata):
        if meta["class_name"] == "HSIL":
            z_act[i, 2] = 5.0
        else:
            z_act[i, 2] = 0.0

    x_hat_full = z_act @ D
    logits_full = mock_sam3.roi_heads.box_predictor.cls_score(x_hat_full).detach()
    probs_full = torch.softmax(logits_full, dim=-1)

    W_D = D @ W_cls.T
    mean_delta_logits = z_act.mean(dim=0).unsqueeze(-1) * W_D

    occ_res = {
        "logits_orig": logits_full,
        "probs_orig": probs_full,
        "logits_full": logits_full,
        "probs_full": probs_full,
        "cell_max_act": z_act,
        "roi_spatial_activations": None,
        "target_layer": "box_head",
        "is_bsf": False,
        "num_concepts": num_concepts,
        "z_act_box": z_act,
        "z_blk_box": None,
        "W_D": W_D,
        "W_atoms": None,
        "mean_delta_logits": mean_delta_logits,
        "sae_model": mock_sae,
        "atoms": None,
        "D": D,
        "roi_hat_full": None,
        "z_roi": None,
        "z_blk_roi": None,
        "mean_roi_contrib": None,
        "logits_minus_c_zero": None,
        "logits_minus_c_mean": None,
    }

    for ab_mode in ("zero", "mean"):
        df_single = compute_single_concept_causal_attribution(
            occ_res=occ_res,
            metadata=metadata,
            num_concepts=num_concepts,
            class_to_logit_idx=class_to_logit_idx,
            logit_idx_to_class=logit_idx_to_class,
            ablation_mode=ab_mode,
            device=device,
        )
        assert len(df_single) == num_concepts
        for col in ("concept_id", "top_causal_class", "max_mean_margin_drop", "max_mean_logit_drop", "mean_margin_drop_HSIL"):
            assert col in df_single.columns

        c2_row = df_single[df_single["concept_id"] == 2].iloc[0]
        assert c2_row["mean_logit_drop_HSIL"] > 0, f"Expected positive logit drop for C2 on HSIL ({ab_mode})"
        assert c2_row["mean_margin_drop_HSIL"] > 0, f"Expected positive margin drop for C2 on HSIL ({ab_mode})"

        # Exactness check: zero-ablation delta_logit == Gradient x Contribution (z * (D @ W_cls.T))
        if ab_mode == "zero":
            hsil_cells = [i for i, m in enumerate(metadata) if m["class_name"] == "HSIL"]
            expected_grad_contrib = float((z_act[hsil_cells, 2] * W_D[2, hsil_idx]).mean().item())
            assert abs(c2_row["mean_logit_drop_HSIL"] - expected_grad_contrib) < 1e-4

        df_cum = compute_cumulative_occlusion_curves(
            occ_res=occ_res,
            df_single=df_single,
            metadata=metadata,
            sam3_model=mock_sam3,
            class_to_logit_idx=class_to_logit_idx,
            device=device,
            ablation_mode=ab_mode,
            rank_metric="mean_margin_drop",
        )
        assert len(df_cum) > 0
        assert "targeted_mean_fg_prob" in df_cum.columns
        assert sorted(df_cum["m"].unique().tolist()) == OCCLUSION_BUDGETS

        df_summary = summarize_cross_model_faithfulness({"TestSAE": df_cum}, ablation_mode=ab_mode)
        assert len(df_summary) == 1
        assert "drop_gap_5" in df_summary.columns

    print("Single, cumulative, and exactness tests passed!")


def test_hirescam_and_ompsae_fallback():
    print("Testing RoI Concept HiResCAM (differentiable + non-differentiable OMPSAE fallback)...")
    torch.manual_seed(42)
    mock_sam3 = _MockSAM3(1024)
    pooled_roi = torch.randn(1, 256, 11, 11)

    for no_grad_enc in (False, True):
        sae = _Mock1DSAE(1024, 16, no_grad_encode=no_grad_enc)
        sal = compute_concept_roi_hirescam(
            sam3_model=mock_sam3,
            sae_model=sae,
            pooled_roi=pooled_roi,
            concept_ids=2,
            is_bsf=False,
            mode="hirescam",
        )
        assert sal.shape == (11, 11)
        assert float(sal.min()) >= 0.0 and float(sal.max()) <= 1.0 + 1e-6
        assert float(sal.max()) > 0.0, f"Expected non-zero HiResCAM map (no_grad_enc={no_grad_enc})"
    print("HiResCAM tests passed!")


def test_visualizations():
    print("Testing Section F: Publication-quality visualizations generation...")
    class_to_logit_idx, logit_idx_to_class = build_class_logit_mappings()
    num_cells = 16
    num_concepts = 12
    input_dim = 1024

    torch.manual_seed(42)
    np.random.seed(42)

    mock_sam3 = _MockSAM3(input_dim)
    mock_sae = _Mock1DSAE(input_dim, num_concepts)

    rows = []
    for c in range(num_concepts):
        r = {
            "concept_id": c,
            "ablation_mode": "zero",
            "top_causal_class": PRIMARY_CLINICAL_CLASSES[c % 8],
            "max_mean_margin_drop": float(np.random.uniform(0.1, 2.5)),
            "max_mean_logit_drop": float(np.random.uniform(0.1, 2.5)),
            "max_mean_prob_drop": float(np.random.uniform(0.05, 0.4)),
            "overall_flip_rate": float(np.random.uniform(0.0, 0.3)),
        }
        for cn in PRIMARY_CLINICAL_CLASSES:
            r[f"mean_margin_drop_{cn}"] = float(np.random.uniform(-0.5, 2.0))
            r[f"mean_logit_drop_{cn}"] = float(np.random.uniform(-0.1, 2.0))
            r[f"mean_prob_drop_{cn}"] = float(np.random.uniform(-0.02, 0.3))
            r[f"active_prob_drop_{cn}"] = float(np.random.uniform(0.0, 0.4))
            r[f"flip_rate_{cn}"] = float(np.random.uniform(0.0, 0.5))
        rows.append(r)
    df_single = pd.DataFrame(rows).sort_values(by="max_mean_margin_drop", ascending=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_out_dir = Path(tmpdir)

        # 1. Heatmap
        heatmap_path = str(test_out_dir / "test_heatmap.png")
        plot_causal_attribution_heatmap(df_single, "TestSAE", heatmap_path)
        assert os.path.exists(heatmap_path) and os.path.getsize(heatmap_path) > 10000

        # 2. Cumulative curves
        cum_rows = []
        for cn in PRIMARY_CLINICAL_CLASSES:
            p0 = float(np.random.uniform(0.6, 0.9))
            for m in OCCLUSION_BUDGETS:
                t_drop = float(1.0 - np.exp(-m / 6.0)) * 0.8
                r_drop = float(1.0 - np.exp(-m / 20.0)) * 0.3
                cum_rows.append({
                    "ablation_mode": "zero",
                    "class_name": cn,
                    "m": m,
                    "targeted_mean_prob": max(0.01, p0 - t_drop),
                    "targeted_mean_fg_prob": max(0.01, p0 - t_drop),
                    "targeted_mean_logit": 3.0 - m * 0.1,
                    "targeted_class_retention_pct": max(0.0, 100.0 - t_drop * 100.0),
                    "targeted_flip_rate_pct": min(100.0, t_drop * 100.0),
                    "random_mean_prob": max(0.01, p0 - r_drop),
                    "random_mean_fg_prob": max(0.01, p0 - r_drop),
                    "random_mean_logit": 3.0 - m * 0.03,
                    "random_class_retention_pct": max(0.0, 100.0 - r_drop * 100.0),
                    "random_flip_rate_pct": min(100.0, r_drop * 100.0),
                })
        df_cum = pd.DataFrame(cum_rows)
        curves_path = str(test_out_dir / "test_curves.png")
        plot_cumulative_occlusion_curves(df_cum, "TestSAE", curves_path)
        assert os.path.exists(curves_path) and os.path.getsize(curves_path) > 10000

        # 3. Qualitative panels (box_head + HiResCAM)
        metadata = []
        for i in range(num_cells):
            cls_n = PRIMARY_CLINICAL_CLASSES[i % len(PRIMARY_CLINICAL_CLASSES)]
            metadata.append({
                "cell_idx": i,
                "image_path": "non_existent.png",
                "image_filename": f"img_{i}.png",
                "class_name": cls_n,
                "orig_class": class_to_logit_idx[cls_n] - 1,
                "logit_idx": class_to_logit_idx[cls_n],
                "x1_pad": 450.0, "y1_pad": 450.0, "x2_pad": 550.0, "y2_pad": 550.0,
                "cx_pad": 500.0, "cy_pad": 500.0, "w_pad": 100.0, "h_pad": 100.0,
            })

        W_cls = mock_sam3.roi_heads.box_predictor.cls_score.weight.detach()
        D = mock_sae.get_dictionary().detach()
        W_D = D @ W_cls.T
        z_act = torch.rand(num_cells, num_concepts)
        logits_full = torch.randn(num_cells, 9)
        probs_full = torch.softmax(logits_full, dim=-1)

        occ_res = {
            "probs_full": probs_full,
            "logits_full": logits_full,
            "roi_spatial_activations": None,
            "cell_max_act": z_act,
            "target_layer": "box_head",
            "is_bsf": False,
            "sae_model": mock_sae,
            "z_act_box": z_act,
            "z_blk_box": None,
            "W_D": W_D,
            "W_atoms": None,
            "mean_delta_logits": z_act.mean(dim=0).unsqueeze(-1) * W_D,
        }
        cached_data = {"pooled_rois": torch.randn(num_cells, 256, 11, 11)}

        panels_path = str(test_out_dir / "test_panels.png")
        plot_qualitative_occlusion_panels(
            occ_res=occ_res,
            cached_data=cached_data,
            sam3_model=mock_sam3,
            metadata=metadata,
            df_single=df_single,
            class_to_logit_idx=class_to_logit_idx,
            logit_idx_to_class=logit_idx_to_class,
            sae_type="TestSAE",
            save_path=panels_path,
            ablation_mode="zero",
            device=torch.device("cpu"),
        )
        assert os.path.exists(panels_path) and os.path.getsize(panels_path) > 10000
    print("Visualizations tests passed!")


if __name__ == "__main__":
    test_class_logit_mappings()
    test_single_and_cumulative_occlusion_math()
    test_hirescam_and_ompsae_fallback()
    test_visualizations()
    print("\n[SUCCESS] All unit tests passed!")
