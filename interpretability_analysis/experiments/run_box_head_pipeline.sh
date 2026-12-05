#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# GPU Server Pipeline: box_head-Centric Interpretability (1024-D TwoMLPHead)
# ==============================================================================
# Configurable paths & GPU knobs (override via env vars if needed)
BASE_IMAGE_DIR="${BASE_IMAGE_DIR:-./RIVA/images/images}"
ANNOTATIONS_PATH="${ANNOTATIONS_PATH:-./RIVA/annotations/annotations}"
WEIGHT_CKPT="${WEIGHT_CKPT:-./weights/rcnn_best_anchors/best_checkpoint.pth}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LOGGER="${LOGGER:-wandb}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE_BSF="${BATCH_SIZE_BSF:-1024}"
BATCH_SIZE_1D="${BATCH_SIZE_1D:-512}"   # safe for 16,384-atom 1D SAEs
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
K="${K:-32}"
BSF_EXP="${BSF_EXP:-4.0}"               # 4,096 atoms = 1,024 x 4D blocks
SAE_1D_EXP="${SAE_1D_EXP:-16.0}"        # 16,384 1D atoms (4x capacity, same L0=32)

echo "======================================================================"
echo "Config: target_layer=box_head | K=${K} | BSF_EXP=${BSF_EXP} | SAE_1D_EXP=${SAE_1D_EXP}"
echo "        BASE_IMAGE_DIR=${BASE_IMAGE_DIR}"
echo "        ANNOTATIONS_PATH=${ANNOTATIONS_PATH}"
echo "        WEIGHT_CKPT=${WEIGHT_CKPT}"
echo "======================================================================"

echo "======================================================================"
echo "Step 1a: Train matched-capacity 1D SAEs (16,384 atoms, k=${K}) on box_head"
echo "======================================================================"
"${PYTHON_BIN}" interpretability_analysis/train_saes.py \
    --target_layer box_head \
    --models TopKSAE RATopKSAE MPSAE OMPSAE \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE_1D}" \
    --k "${K}" \
    --expansion_factor "${BSF_EXP}" \
    --sae_1d_expansion_factor "${SAE_1D_EXP}" \
    --ratopk_delta 1.0 \
    --ratopk_use_multiplier \
    --base_image_dir "${BASE_IMAGE_DIR}" \
    --weight_checkpoint "${WEIGHT_CKPT}" \
    --overwrite_results \
    --skip_compare \
    --logger "${LOGGER}"

echo "======================================================================"
echo "Step 1b: Train BSFs (1,024 x 4D = 4,096 atoms, l0=${K}) on box_head"
echo "======================================================================"
"${PYTHON_BIN}" interpretability_analysis/train_saes.py \
    --target_layer box_head \
    --models VanillaBSF GrassmannianBSF \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE_BSF}" \
    --k "${K}" \
    --block_size 4 \
    --expansion_factor "${BSF_EXP}" \
    --base_image_dir "${BASE_IMAGE_DIR}" \
    --weight_checkpoint "${WEIGHT_CKPT}" \
    --skip_compare \
    --logger "${LOGGER}"

echo "======================================================================"
echo "Step 1c: Within-family dictionary comparisons on box_head"
echo "======================================================================"
"${PYTHON_BIN}" interpretability_analysis/train_saes.py \
    --target_layer box_head \
    --compare_only \
    --overwrite_results \
    --k "${K}" \
    --block_size 4 \
    --expansion_factor "${BSF_EXP}" \
    --sae_1d_expansion_factor "${SAE_1D_EXP}" \
    --base_image_dir "${BASE_IMAGE_DIR}" \
    --weight_checkpoint "${WEIGHT_CKPT}" \
    --logger none

echo "======================================================================"
echo "Step 2: Downstream Faster R-CNN Faithfulness on box_head (--split test)"
echo "======================================================================"
"${PYTHON_BIN}" interpretability_analysis/evaluate_downstream_faithfulness.py \
    --target_layer box_head \
    --split test \
    --k "${K}" \
    --block_size 4 \
    --expansion_factor "${BSF_EXP}" \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --base_image_dir "${BASE_IMAGE_DIR}" \
    --weight_checkpoint "${WEIGHT_CKPT}"

echo "======================================================================"
echo "Step 3: Supervised Bethesda Concept Attribution (--split test)"
echo "        (Gradient x Contribution + Margin + HiResCAM + Manifolds)"
echo "======================================================================"
"${PYTHON_BIN}" interpretability_analysis/bethesda_concept_attribution.py \
    --target_layer box_head \
    --sae_types GrassmannianBSF VanillaBSF OMPSAE MPSAE TopKSAE RATopKSAE \
    --split test \
    --heatmap_metric margin_grad_contrib \
    --k "${K}" \
    --block_size 4 \
    --expansion_factor "${BSF_EXP}" \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --base_image_dir "${BASE_IMAGE_DIR}" \
    --annotations_path "${ANNOTATIONS_PATH}" \
    --weight_checkpoint "${WEIGHT_CKPT}"

echo "======================================================================"
echo "Step 4: Causal Concept Occlusion (--split test --ablation_mode both)"
echo "======================================================================"
"${PYTHON_BIN}" interpretability_analysis/concept_occlusion_experiment.py \
    --target_layer box_head \
    --sae_types GrassmannianBSF VanillaBSF OMPSAE MPSAE TopKSAE RATopKSAE \
    --split test \
    --ablation_mode both \
    --k "${K}" \
    --block_size 4 \
    --expansion_factor "${BSF_EXP}" \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --base_image_dir "${BASE_IMAGE_DIR}" \
    --annotations_path "${ANNOTATIONS_PATH}" \
    --weight_checkpoint "${WEIGHT_CKPT}"

echo "======================================================================"
echo "Step 5a: Unsupervised Manifold Analysis on box_head"
echo "======================================================================"
for MODEL in GrassmannianBSF VanillaBSF OMPSAE TopKSAE; do
    "${PYTHON_BIN}" interpretability_analysis/analyze_bsf_manifolds.py \
        --target_layer box_head \
        --sae_type "${MODEL}" \
        --k "${K}" \
        --block_size 4 \
        --expansion_factor "${BSF_EXP}" \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --base_image_dir "${BASE_IMAGE_DIR}" \
        --annotations_file "${ANNOTATIONS_PATH}" \
        --weight_checkpoint "${WEIGHT_CKPT}"
done

echo "======================================================================"
echo "Step 5b: Paper Figure 9 & Standard Visualizations on box_head"
echo "======================================================================"
for BSF_MODEL in GrassmannianBSF VanillaBSF; do
    "${PYTHON_BIN}" interpretability_analysis/visualize_bsf_paper_fig9.py \
        --target_layer box_head \
        --sae_type "${BSF_MODEL}" \
        --directional_sae_type OMPSAE \
        --k "${K}" \
        --block_size 4 \
        --expansion_factor "${BSF_EXP}" \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --base_image_dir "${BASE_IMAGE_DIR}" \
        --weight_checkpoint "${WEIGHT_CKPT}"
done

for VIS_MODEL in GrassmannianBSF OMPSAE TopKSAE; do
    "${PYTHON_BIN}" interpretability_analysis/visualize_saes.py \
        --target_layer box_head \
        --sae_type "${VIS_MODEL}" \
        --k "${K}" \
        --block_size 4 \
        --expansion_factor "${BSF_EXP}" \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --base_image_dir "${BASE_IMAGE_DIR}" \
        --weight_checkpoint "${WEIGHT_CKPT}"
done

echo "======================================================================"
echo "All box_head interpretability experiments completed successfully!"
echo "======================================================================"
