# Datasets and splits

## E016 sequence and structure data

E016 used the Protein Data Bank (PDB) to compare models that see amino-acid sequences with models that also see backbone coordinates. A PDB entry can contain several chains, and different entries can describe the same chain sequence. Counting each observation as a new sequence would give heavily studied proteins more influence.

### From PDB entries to training examples

1. **Identify sequences.** Each unique full polymer sequence of 20–500 standard amino acids has one identifier, the SHA-256 hash of its sequence. Two chains with exactly the same sequence share this identifier.
2. **Associate structural observations.** An observation links a sequence to a particular measured structure. The joint study requires one alpha-carbon (Cα) position per residue in sequence order. A fragment or an observation with missing Cα coordinates cannot supply a complete training trace. A sequence with at least one eligible observation can enter the joint study.
3. **Group related sequences.** Closely related chains can make prediction look easier if one appears in training and another in evaluation. The split assigns each protected group to a single partition. Every observation follows its sequence into that partition.

The similarity screen used at least 50% amino-acid identity across an alignment covering at least 80% of each full sequence. A second check addressed shorter proteins contained in longer ones. It required at least 70% identity, 80% coverage of the shorter sequence and spans of at least 50 residues. Remote relatives and short shared regions can escape these checks. The split therefore cannot establish generalization to entirely new protein families.

### Which proteins did each model use?

TRAIN supplies examples for fitting. Validation guides checkpoint selection. TEST provides the pool for evaluation after selection. The table counts eligible records in each partition.

| Unit | TRAIN | Validation | TEST |
|---|---:|---:|---:|
| Unique full sequences (S2) | 118,219 | 14,775 | 14,775 |
| Joint-eligible identities (S1/J1/J2) | 21,475 | 2,947 | 2,949 |
| Structural observations | 63,315 | 4,281 | 4,288 |

**S1, J1 and J2** used the same training identities and prediction positions. S1 received only the sequence prefix and target length. J1 and J2 also received the observed prefix coordinates. J2 added chemistry descriptors computed from residue identities.

**S2** used the full sequence pool, including proteins without a complete Cα observation. Its training run sampled 117,694 of the 118,219 eligible identities. Its primary evaluation drew from this broader population. The four-model comparison used a [common subset](results_and_evidence.md#e016-selection-versus-evaluation) drawn from the joint-eligible population.

The training sampler chooses a sequence, a target position and, where available, one of that sequence’s observations using separate random streams. For example, a sequence with three structures counts once when sampling identities and offers three possible coordinate traces. Later studies allowing partial structures used different eligibility criteria.

### Data access and provenance

The [split implementation](https://github.com/simostocco/proteinGen/tree/dbc43ebde00e2fb0a31ed1100d6ecb88ef6532c0) and `pdb_supervised_split_50id80cov_20261016_v1/FINAL_REPORT.md` define the populations. The [assignment reader](../src/protein_joint_sac/data/pdb_split_proposal.py) checks sequence hashes, group membership and coordinate provenance.

The [scaled loader](../src/protein_joint_sac/data/scaled_supervised.py) requires PyArrow, NumPy and PyTorch. `Data(data_root=..., coordinates=True)` expects the original mounted research root with `pdb_supervised_split_50id80cov_20261016_v1` and `e016_real_pdb_pilots_20261016_v1`. It checks the original mount, manifests, prior hashes, population counts and coordinate lengths. It caches TRAIN and validation coordinates in memory. The final evaluator reads TEST separately. The [external inventory](publication/external_evidence.json) records file fingerprints. The [CPU example](../examples/README.md#e016-forward-pass) needs none of these data.

## Earlier PDB datasets for structural and sequence studies

[Earlier run records](experiment_timeline.md) identify per-run parquet manifests, TRAIN normalization and masks. Earlier preprocessing could omit residues without usable coordinates. The resulting sequence can therefore differ from the full polymer. As documented in `thesis_pdb_sequence_audit_v1/DATASET_LINEAGE.md`, combining identical sequences within each entry reduced 506,919 merged chain rows to 338,481. MMseqs2 clustered 146,872 unique sequences after preprocessing at 30% identity and 80% coverage of both sequences. PDB and cluster grouping protected the split, seed 42.

| View | TRAIN | Validation | TEST |
|---|---:|---:|---:|
| All structures after collapse | 270,785 | 33,848 | 33,848 |
| Unique sequences after preprocessing within each split | 96,549 | 25,257 | 25,066 |
| E007 accepted rows | 230,132 | 23,161 | — |
| E011/E012 sequence rows | 231,743 | 23,307 | — |

A dash means outside this comparison. E012 TRAIN contains 87,930 unique sequences after preprocessing. Repeated rows affect counts. The E007 filter excludes 1,611 TRAIN and 146 validation records present in E012. The two 2,048-identity panels are validation subsets. “Independent” is a historical panel name.

**Leakage risk.** The retrospective `thesis_pdb_sequence_audit_v2/E012_HOMOLOGY_SCOPE_V2.md` found no identical sequences across splits after preprocessing but four groups of identical full polymers. Detected relationships affected 1,784/23,307 validation rows using preprocessed sequences and 4,676/23,307 combining preprocessed and reconstructed full sequences. The assessed sensitivity subsets retain 1,616 primary and 1,594 independent identities. Missing full representations for 15,733 TRAIN rows and heuristic search limits leave zero identities certified under the strict full-scope rule. Preserve the original panels and label sensitivity analyses separately.

## Interpreting new comparisons

Estimate frequencies, priors and scaling from TRAIN alone. Fix the grouping rules, panels and evaluation criteria before fitting. E016 used TEST, and E017 records leave the extent of later TEST use uncertain. Independent confirmation requires a fresh evaluation set. The example CSV checks detect repeated identifiers and identical sequences across files, but do not screen for related proteins.
