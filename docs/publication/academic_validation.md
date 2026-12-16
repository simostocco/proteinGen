# Academic integration validation · 2026-12-16

Software revision `1ed8bc011c76e81714eebce31598c080c7c3b250`, based on `431e1d256f167df9ddeb43201f4b995b3e437d26`. The final documentation check includes this page. The [November report](validation.md) used a different environment and test selection.

## Environment and installation

A fresh Linux virtual environment excluded system site packages. Installed the CPU build of PyTorch and project dependencies, then installed a non-editable wheel from a temporary Git export. Verified the [README installation](../../README.md#install-and-run) with standard isolated build dependencies. Python 3.12.11, torch 2.16.0+cpu, NumPy 2.5.5, pandas 3.1.2, PyArrow 26.0.1, PyYAML 6.0.5, gemmi 0.7.5, MDAnalysis 2.11.0, matplotlib 3.11.2, seaborn 0.13.2, tqdm 4.70.2, tensorboard 2.22.0, pytest 9.2.0 and Ruff 0.17.7. These describe one installation. Other Python versions and platforms remain unverified.

- `pip check` passed. Wheel metadata included the 11 runtime dependencies, dev extras and both console entry points. Outside the checkout, isolated Python imported 20 selected modules from site-packages and matched their bytes against source. CUDA was unavailable.
- The [examples](../../examples/README.md) ran without research assets. The two sequence records, both geometric cases and four historical panels yielded identical JSON across two runs each. The canonical scorer example passed. Both commands returned 2 and identified a missing input. An initial harness expected identical OS error text. NumPy uses different wording. The repeated check verified the exit code, path and absence of traceback.
- Pytest exercises the source tree. Separate installed-command checks above guard against tests passing solely through the configured source path.

## Focused CPU selection

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q -rs -p no:cacheprovider \
  tests/sequence/test_baselines.py tests/sequence/test_e012_causal_rope.py \
  tests/test_e011_sequence_context.py tests/test_geometry_cli.py \
  tests/test_distance_matrix_quality.py tests/test_public_joint_geometry.py \
  tests/test_joint_contracts.py tests/test_reaggregate_e012.py \
  tests/test_publication_docs.py tests/sequence/test_vocabulary_dataset.py \
  tests/test_e013_unconditional_equivariant_denoiser.py tests/test_e015_losses.py \
  tests/test_e015_multiscale.py tests/test_e015_parity_equivariance.py \
  tests/test_e015_pcgrad.py tests/test_e015_self_conditioning.py
ruff check src scripts tests examples
```

107 passed, no skips. Ruff passed. This includes hand-counted probabilities, normalization under nonuniform logits, exact-overlap and malformed-input checks, archived CE checks, corrupt-file rejection, geometric counterexamples, joint prefix validation, signed-coordinate inversion, density gradients, SAC terminal handling and guide links.

## Evidence verification

- The [import ledger](integration_sources.json) contains 44 unique paths. Compared with original Git objects, 31 source paths matched byte for byte and six carried documented adaptations. Seven original reports or figures matched SHA-256. The methodology scorer is included in the 31.
- All four [historical JSON fingerprints](../../examples/historical_e012/sources.json) and four derived CSV fingerprints matched. All 8,192 rows agreed numerically in each projected column. All 23 [external evidence fingerprints](external_evidence.json) matched. The 18 unique pinned GitHub targets in the release guides resolved against privately restored Git objects. This checks object identity locally, not network availability.
- The scaled selection seal matched the recorded TEST event and protocol. The four S2 panel hashes were distinct. Both local J1/J2 checkpoint byte hashes agreed with [frozen selections](scaled_e016.json). No checkpoint was loaded.

The full historical suite, training, GPU behavior, inference compatibility, external evaluators and raw experiment replication were outside this check. [Manuscript reconciliation](../handoff.md) remains pending.
