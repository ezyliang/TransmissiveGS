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
# Reproduce the seven Blender scenes one after another and print the test metrics.
#
#   bash scripts/run_all.sh [output_root]
#   SCENES="compact hatchback facade glazing" bash scripts/run_all.sh     # the real-world scenes

set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=${1:-output}
SCENES=${SCENES:-"bookshelf car computer house pyramid garage dome"}

for scene in $SCENES; do
    bash scripts/run_scene.sh "$scene" "$ROOT/$scene"
done

for scene in $SCENES; do
    result=$(ls "$ROOT/$scene"/results_test_*.json | sort -V | tail -n 1)
    python -c "import json, sys; m = json.load(open(sys.argv[2]))['mean']; \
print(f'{sys.argv[1]:10s} ' + '  '.join(f'{k} {v:.4f}' for k, v in m.items()))" "$scene" "$result"
done
