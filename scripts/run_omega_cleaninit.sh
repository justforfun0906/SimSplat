#!/usr/bin/env bash
# Track B Fix B2: Run OMeGa depth-supervised MeshGS initialized with our clean Stage-A2 SDF mesh
# instead of MASt3R's ghost-blanket-ridden init_mesh_mast3r.ply.
set -euo pipefail

SCENE=${1:-3db0a1c8f3}
STEPS=${2:-15000}
WS="${SIMSPLAT_WORKSPACE:-$(cd "$(dirname "$0")/../.." && pwd)}"
IN="$WS/dataset/scannetpp_omega/$SCENE/omega_input"
CLEAN_MESH="$WS/unified_real2sim/outputs/$SCENE/simsplat_da3/mesh.ply"
OUT="$WS/unified_real2sim/outputs/$SCENE/omega_cleaninit"
mkdir -p "$OUT"

export CUDA_HOME="${CUDA_HOME:-$HOME/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
export PYTHONPATH="$WS/OMeGa${PYTHONPATH:+:$PYTHONPATH}"

PY="$WS/.venv/omega-3.10/bin/python"

# Sample 500k clean RGB-neutral points from the Stage-A2 clean SDF mesh for --vfm-point-path
if [[ ! -e "$OUT/init_points.ply" ]]; then
  "$PY" -c "
import trimesh, numpy as np
m = trimesh.load_mesh('$CLEAN_MESH', process=False)
pts, _ = trimesh.sample.sample_surface(m, 500000, seed=42)
pc = trimesh.PointCloud(pts, colors=np.full((len(pts), 4), [128, 128, 128, 255], dtype=np.uint8))
pc.export('$OUT/init_points.ply')
print('Sampled 500k init points from clean SDF mesh')
"
fi

cd "$WS/OMeGa/examples"
"$PY" simple_trainer_meshgs_depth.py \
  --disable-viewer \
  --data-dir "$IN" \
  --result-dir "$OUT/train_run" \
  --path-to-mesh "$CLEAN_MESH" \
  --vfm-init --vfm-point-path "$OUT/init_points.ply" \
  --app-opt --mesh-loss --normal-map-on --mono-normal-loss --depth-supervision \
  --min-rel-scale 0.5 --mesh-refine-start-iter 1000 --remove-start-iter 1000 \
  --max-steps "$STEPS" \
  --eval-steps "$STEPS" --save-steps "$STEPS" \
  > "$OUT/omega_cleaninit.log" 2>&1

printf -v STEP_STR "%05d" "$((STEPS - 1))"
cp "$OUT/train_run/plys/mesh_${STEP_STR}_rank0.ply" "$OUT/mesh.ply"
cp "$OUT/train_run/ckpts/ckpt_$((STEPS - 1))_rank0.pt" "$OUT/ckpt_final.pt"
echo "[$SCENE/omega_cleaninit] DONE -> $OUT/mesh.ply"
