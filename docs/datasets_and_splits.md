# Datasets, splits and units of analysis

The [external evidence inventory](publication/external_evidence.json) gives relative paths and SHA-256 digests. The directory labels identify the original collections. They do not imply that these files ship in a clone.

## Historical PDB views

[Earlier run records](experiment_timeline.md) identify per-run parquet manifests, TRAIN normalization and masks. Read `thesis_pdb_sequence_audit_v1/DATASET_LINEAGE.md` before comparing counts. Within-entry collapse of identical retained sequences reduced 506,919 merged chain rows to 338,481. MMseqs2 clustered 146,872 unique retained strings at 30% identity and 80% coverage of both sequences. PDB and cluster grouping protected the split, seed 42. A retained sequence can omit residues present in a full polymer.

| View | TRAIN | Validation | TEST |
|---|---:|---:|---:|
| All structures after collapse | 270,785 | 33,848 | 33,848 |
| Distinct retained strings in each split | 96,549 | 25,257 | 25,066 |
| E007 accepted rows | 230,132 | 23,161 | — |
| E011/E012 sequence rows | 231,743 | 23,307 | — |

A dash means outside this comparison. E012 TRAIN contains 87,930 distinct strings. Repeated rows affect counts. The E007 filter excludes 1,611 TRAIN and 146 validation records present in E012. The two 2,048-identity panels are validation subsets. “Independent” is a historical panel name.

**Leakage risk.** The retrospective `thesis_pdb_sequence_audit_v2/E012_HOMOLOGY_SCOPE_V2.md` found zero exact retained cross-split groups but four exact full-polymer groups. Detected relationships affected 1,784/23,307 validation rows using retained sequences and 4,676/23,307 combining retained and reconstructed full sequences. The assessed sensitivity subsets retain 1,616 primary and 1,594 independent identities. Missing full representations for 15,733 TRAIN rows and heuristic search limits leave zero identities certified under the strict full-scope rule. Preserve the original panels and label sensitivity analyses separately.

## Scaled E016 PDB proposal

The separate [proposal revision](https://github.com/simostocco/proteinGen/tree/dbc43ebde00e2fb0a31ed1100d6ecb88ef6532c0) and `pdb_supervised_split_50id80cov_20261016_v1/FINAL_REPORT.md` describe a practical screen at 50% identity and 80% coverage of both full sequences. A containment safeguard uses 70% identity, 80% coverage of the shorter sequence and spans ≥50 residues. This does not close all remote-homology or co-occurrence paths.

| Unit | TRAIN | Validation | TEST |
|---|---:|---:|---:|
| Unique full sequences (S2) | 118,219 | 14,775 | 14,775 |
| Joint-eligible identities (S1/J1/J2) | 21,475 | 2,947 | 2,949 |
| Structural observations | 63,315 | 4,281 | 4,288 |

The [scaled loader](../src/protein_joint_sac/data/scaled_supervised.py) requires PyArrow, NumPy and PyTorch. `Data(data_root=..., coordinates=True)` expects the original mounted research root with `pdb_supervised_split_50id80cov_20261016_v1` and `e016_real_pdb_pilots_20261016_v1`. The historical drive restriction, proposal and prior seals, population counts and coordinate hashes remain active. Coordinates are cached in RAM for TRAIN and validation. The separate finalizer handled TEST. No such mount is needed for the [synthetic example](../examples/README.md#e016-forward-pass).

The loader checks ownership and polymer length. A target position, an observation and a protected group are different sampling units. S2 actually visited 117,694 TRAIN identities. Its primary evaluation samples from the larger population. The matched view uses joint eligibility. Later partial-observation continuations require their own contracts.

## Boundaries for reuse

Use TRAIN only for estimating frequencies, priors and scaling. Freeze grouping, observation ownership, panel seeds, exclusions and selection rules before validation. Keep TEST access logs across research lines. The recorded scaled TEST event establishes exposure, and later E017 records leave historical access uncertain. A future confirmatory comparison needs independently protected groups, full-polymer coverage and fresh evaluation. The example CSV overlap guard checks IDs and identical strings only.
