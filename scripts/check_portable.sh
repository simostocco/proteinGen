#!/usr/bin/env bash
# Run from a checkout with the package and development dependencies installed.
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
python -m pip check
ruff check src scripts tests examples
python -m pytest -q -rs -p no:cacheprovider \
  tests/sequence/test_baselines.py tests/sequence/test_e012_causal_rope.py \
  tests/test_e011_sequence_context.py tests/test_geometry_cli.py \
  tests/test_distance_matrix_quality.py tests/test_public_joint_geometry.py \
  tests/test_joint_contracts.py tests/test_e016_scaled.py tests/test_reaggregate_e012.py \
  tests/test_publication_docs.py tests/sequence/test_vocabulary_dataset.py \
  tests/test_e013_unconditional_equivariant_denoiser.py tests/test_e015_losses.py \
  tests/test_e015_multiscale.py tests/test_e015_parity_equivariance.py \
  tests/test_e015_pcgrad.py tests/test_e015_self_conditioning.py

# Exercise the installed entry points outside pytest's source path.
examples="$PWD/examples"
cd "${TMPDIR:-/tmp}"
python -I -c 'import torch, protein_joint_sac.contracts, protein_sequence_generation.common_support; assert not torch.cuda.is_available()'
proteingen-baselines "$examples/sequence/train.csv" "$examples/sequence/evaluate.csv"
proteingen-geometry "$examples/geometry/valid.csv"
proteingen-geometry "$examples/geometry/invalid.csv"
python -I "$examples/historical_e012/reaggregate.py"
python -I "$examples/e016/forward.py"
