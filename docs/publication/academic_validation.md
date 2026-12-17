# Portable CPU validation

From the repository root, follow the [installation instructions](../../README.md#install-and-run) and include the development dependencies. To test a wheel in a fresh environment with CPU PyTorch installed, run the following.

```bash
python -m pip install '.[dev]'
bash scripts/check_portable.sh
```

The [workflow](../../.github/workflows/portable-tests.yml) runs the [same script](../../scripts/check_portable.sh) on Ubuntu with Python 3.12. It checks dependencies, runs Ruff and a focused pytest selection, then exercises the installed commands outside the source directory. Use the script for local reproduction. The default unfiltered historical suite has additional prerequisites.

## E016 CPU validation

A fresh Python 3.12 environment with torch 2.16.0+cpu installed a wheel from an export of `feaa09c`. The [portable script](../../scripts/check_portable.sh) passed 128 tests, Ruff, dependency checks and the installed examples outside the checkout. The initialized example repeated byte for byte in this environment. This is a local check.

A separate comparison used the [original execution revision](../architecture.md#e016-scaled-comparison), the hash-bound external registry and the original chemistry adapter. All 440 table values and the column order matched. For each of S1, S2, J1 and J2, the initialized model and then the [selected local state](scaled_e016.json) were checked. Each state matched its SHA-256, scratch initialization, frozen configuration, geometry version and entry point hashes. CPU loading used `weights_only=True` and strict model keys.

For an empty prefix and the [four-residue fixture](../../examples/e016/forward.py), integrated and original CPU logits, batched scores and losses matched exactly under the same execution settings. The joint comparison also included latent parameters for F. This does not imply bitwise portability across CPU kernels. The [offline tests](../../tests/test_e016_scaled.py) use tolerances for arithmetic and verify the feature and file hashes. The installed optional command was also checked with both joint checkpoints. CI requires no external files. No training, GPU evaluation, TEST replay or generation qualification was performed.

## Cleanup verification · 2026-12-16

The local CPU run on the cleanup candidate following `b3b0acb` passed **120 tests with no skips**. The clean installation used Python 3.12.11 and torch 2.16.0+cpu. The workflow was exercised locally. Hosted execution remains unverified.

- Nine new scoring cases reproduced the original defects before correction. The scorer now rejects misaligned tensors and normalizes over residue outputs independently when a special token dominates.
- Two additional archived-score checks reject missing panels and incorrect columns. Two geometry cases confirm that a passing Gram test can coexist with asymmetric or negative input distances.
- All four [historical score panels](../../examples/historical_e012/sources.json) retain the original projections. All 8,192 rows matched the source values in the four included columns. The release scorer changes future evaluations only.
- The [ledger](integration_sources.json) identifies 26 byte-identical Git imports, 11 documented adaptations and seven report or figure files. The J1 report copy omits two directory prefixes. Its source hash and release hash are recorded separately.
- The [external inventory](external_evidence.json) now covers 40 records. Verification against private evidence and historical Git objects was performed locally. CI only needs the release checkout.

The earlier cleanup performed no model training, GPU evaluation or checkpoint inference. [Manuscript reconciliation](../reproducibility.md#pending-evidence-reconciliation) remains pending.

## Earlier integration record · 2026-12-16

The following measurements and source counts describe the earlier tree. The original command list remains in this file at revision `99a857d634997191ff7f7c93e726f655cdd31a30`.

Software revision `1ed8bc011c76e81714eebce31598c080c7c3b250`, based on `431e1d256f167df9ddeb43201f4b995b3e437d26`. The final documentation check includes this page. The [November report](validation.md) used a different environment and test selection.

### Earlier environment and installation

A fresh Linux virtual environment excluded system site packages. Installed the CPU build of PyTorch and project dependencies, then installed a non-editable wheel from a temporary Git export. Verified the [README installation](../../README.md#install-and-run) with standard isolated build dependencies. Python 3.12.11, torch 2.16.0+cpu, NumPy 2.5.5, pandas 3.1.2, PyArrow 26.0.1, PyYAML 6.0.5, gemmi 0.7.5, MDAnalysis 2.11.0, matplotlib 3.11.2, seaborn 0.13.2, tqdm 4.70.2, tensorboard 2.22.0, pytest 9.2.0 and Ruff 0.17.7. These describe one installation. Other Python versions and platforms remain unverified.

- `pip check` passed. Wheel metadata included the 11 runtime dependencies, dev extras and both console entry points. Outside the checkout, isolated Python imported 20 selected modules from site-packages and matched their bytes against source. CUDA was unavailable.
- The [examples](../../examples/README.md) ran without research assets. The two sequence records, both geometric cases and four historical panels yielded identical JSON across two runs each. The canonical scorer example passed. Both commands returned 2 and identified a missing input. An initial harness expected identical OS error text. NumPy uses different wording. The repeated check verified the exit code, path and absence of traceback.
- Pytest exercises the source tree. Separate installed-command checks above guard against tests passing solely through the configured source path.

### Earlier CPU selection

107 passed, no skips. Ruff passed. This includes hand-counted probabilities, normalization under nonuniform logits, exact-overlap and malformed-input checks, archived CE checks, corrupt-file rejection, geometric counterexamples, joint prefix validation, signed-coordinate inversion, density gradients, SAC terminal handling and guide links.

### Earlier evidence verification

- The [import ledger](integration_sources.json) contains 44 unique paths. Compared with original Git objects, 31 source paths matched byte for byte and six carried documented adaptations. Seven original reports or figures matched SHA-256. The methodology scorer is included in the 31.
- All four [historical JSON fingerprints](../../examples/historical_e012/sources.json) and four derived CSV fingerprints matched. All 8,192 rows agreed numerically in each projected column. All 23 [external evidence fingerprints](external_evidence.json) matched. The 18 unique pinned GitHub targets in the release guides resolved against privately restored Git objects. This checks object identity locally, not network availability.
- The scaled selection seal matched the recorded TEST event and protocol. The four S2 panel hashes were distinct. Both local J1/J2 checkpoint byte hashes agreed with [frozen selections](scaled_e016.json). No checkpoint was loaded.

The full historical suite, training, GPU behavior, inference compatibility, external evaluators and raw experiment replication were outside this check. [Manuscript reconciliation](../reproducibility.md#pending-evidence-reconciliation) remains pending.
