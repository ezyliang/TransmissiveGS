#!/usr/bin/env bash
#
# TransmissiveGS: Residual-Guided Disentangled Gaussian Splatting for
# Transmissive Scene Reconstruction and Rendering (NeurIPS 2026)
#
# Copyright (C) 2026, Zhenyu Liang, Xiao Zhang, Tianchao Li, Jack C.P. Cheng, Chi-Keung Tang,
# The Hong Kong University of Science and Technology. All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# Train one of the scenes of the paper, then render its test views and report PSNR / SSIM / LPIPS and,
# for the Blender scenes, the normal MAE.
#
#   bash scripts/run_scene.sh <scene> [output_dir]
#
#   scene: bookshelf | car | computer | house (Blender, far field), pyramid | garage | dome (Blender, near field),
#          compact | facade | glazing | hatchback (real world)
#   The GPU is selected with CUDA_VISIBLE_DEVICES.

set -euo pipefail
cd "$(dirname "$0")/.."

SCENE=${1:?"usage: bash scripts/run_scene.sh <scene> [output_dir]"}
OUTPUT=${2:-output/$SCENE}

case "$SCENE" in
    bookshelf|car|computer|house) DATA=data/blender_far_field/$SCENE ;;
    pyramid|garage)               DATA=data/blender_near_field/$SCENE ;;
    dome)                         DATA=data/blender_near_field/circle ;;
    compact|facade|glazing|hatchback) DATA=data/real_world/$SCENE ;;
    *) echo "unknown scene: $SCENE" >&2; exit 1 ;;
esac

python train.py --config "configs/$SCENE.yaml" -s "$DATA" -m "$OUTPUT"
python render.py -m "$OUTPUT"
