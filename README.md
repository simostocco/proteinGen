# ProteinGen

**An empirical study of protein sequence modelling, structural representation and joint sequence–structure learning.**

ProteinGen asks how much a sequence model learns beyond amino-acid frequencies and short contexts, how to improve local geometry without losing global structure, and whether better predictions lead to better generation.

Across E000–E017, better reconstruction, native-prefix likelihood or filtered reward sometimes accompanied failures in free generation. ProteinGen is **not a validated biological protein design system**. The experiments establish no wet-lab function, stability or safety.

## What can I run?

| Task | Interface | Required inputs |
|---|---|---|
| Compare four sequence baselines | `proteingen-baselines` | TRAIN and evaluation CSVs |
| Score a model on full and canonical output supports | [Python scoring API](examples/README.md#compare-count-models) | Aligned logits and residue targets |
| Reaggregate historical E012 scores | [Standalone Python example](examples/README.md#reaggregate-historical-e012-records) | Included score tables |
| Diagnose a Cα distance matrix | `proteingen-geometry` | Square CSV in ångströms |
| Inspect joint-model numerical contracts | [CPU tests](tests/test_joint_contracts.py) | Development dependencies |
| Replay training, J1/J2 inference or RL | [Experimental workflows](scripts/README.md) | External data, model states and matching runtime |

## Install and run

From the repository root, use Python 3.11 or newer. These Linux commands install CPU PyTorch and the package. The examples then run offline without research weights or datasets.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -m pip check
proteingen-baselines examples/sequence/train.csv examples/sequence/evaluate.csv
proteingen-geometry examples/geometry/valid.csv
proteingen-geometry examples/geometry/invalid.csv
python examples/historical_e012/reaggregate.py
```

For development, use `python -m pip install -e '.[dev]'` in the same environment and follow the [CPU checks](docs/publication/academic_validation.md). [pyproject.toml](pyproject.toml) defines package dependencies. The requirements files mirror minimum versions for historical workflows. The [E007 environments](environment/) document specific research runs.

[Input formats and expected outputs](examples/README.md) cover four sequence baselines, canonical-support scoring, recorded E012 metrics and Cα diagnostics. The invalid triangle demonstrates a diagnostic failure in a readable matrix. The synthetic examples test software only.

## Reading guide

- [Research progression E000–E017](docs/research_progression.md) and [results with provenance](docs/results_and_evidence.md)
- [Architecture, feature registry and full J1/J2 source links](docs/architecture.md) and [dataset lineage](docs/datasets_and_splits.md)
- [Reproducibility tiers](docs/reproducibility.md), [CPU validation](docs/publication/academic_validation.md) and [limitations](docs/limitations.md)
- [Contributor handoff and pending evidence checks](docs/handoff.md)

**Scientific reconciliation is pending.** The definitive Version 3 report and final methodology output archives were unavailable. Results below come from retained records. Historical training, checkpoint inference and reinforcement learning remain research workflows.

## Research progression

```mermaid
flowchart TD
    D[Experimental structures and amino-acid sequences] --> S[Audited identities, masks and split manifests]
    S --> M[E000–E004: distance-matrix diffusion]
    S --> Q[E005–E006: sequence and geometry co-design]
    S --> C[E007–E010: coordinate diffusion and refinement]
    S --> L[E011–E012: masked context and causal RoPE controls]
    C --> P[E013–E015: multiscale equivariant coordinate denoising]
    Q --> J[E016: joint autoregressive AA and internal geometry]
    J --> R[E017: frozen reference, geometry policy and constrained post-training]
    M --> E[Geometry, likelihood and generation evaluation]
    L --> E
    P --> E
    R --> E
```

Arrows describe research lineage, not one end-to-end executable model. E010 is reflection-inclusive E(3)/O(3)-equivariant; distances alone cannot encode handedness. E015 uses scalar, polar-vector, pseudoscalar and axial-vector states with an O(3)-typed trunk and an SO(3)-only chiral output. Its local/global multiscale graph and self-conditioning address different limitations from the sequence models. E016/E017 use discrete amino acids and continuous distance/angle/signed-torsion actions; proxy-reward improvement is separate from biological validity.

## Selected evidence

**Generalization is unresolved.** A retrospective check found TRAIN relationships for 4,676 of 23,307 E012 validation rows using retained and reconstructed full sequences. No identities met the strict full-scope certification rule. See the [split audit](docs/datasets_and_splits.md) before comparing scores.

| Study | What the records support | Boundary of the claim |
|---|---|---|
| E000–E004 distance diffusion | Geometric regularizers improve selected matrix consistency metrics; E000/E001 strict geometry acceptance was 0/375. | Compared histories differ; matrix consistency does not establish a valid backbone. |
| E007–E010 coordinate refinement | E010 Phase 4B improved aligned RMSD by about 1.25% with local regression. Phase 4C improved mean local error by 10.510% and aligned Cartesian error by 0.314% over a matched control. | 364 updates per arm and 320 development identities in 4C. The longest stratum regressed 0.5706% and the legacy slope check failed. |
| E011–E012 sequence controls | The masked pilot was inconclusive. Causal cross-entropy worsened on both panels from 5,000 to 10,000 updates. | On the panel named “independent”, final full-output CE exceeded the bigram CE by 0.008007 nats. The supports differ. A separate warm-start run had a different history. |
| E015 multiscale/parity | Recorded same-start adjacent-valid fraction increased 63.260% → 83.783%; local descriptors improved across five lengths. | Twenty primary raw samples; weak evidence of consistent global fold formation. N=192 descriptor energy 4.459 remains above the real-real floor 0.662. |
| E016 scaled comparison | S1 used sequence alone on joint-eligible identities. S2 expanded sequence coverage. J1 added prefix geometry and J2 enabled chemistry features. | Single seed. Native coordinates inform the joint models. S2 selection and matched evaluation used distinct panels. |
| E016 J1 continuation | 30,000 additional real-PDB updates; native-prefix-conditioned validation PPL 15.865763 → 15.733081. | Generation safeguard failed; candidate not promoted. This PPL is not an unconditional sequence-only metric. |
| E017 constrained geometry RL | V9.5 expanded validation found filtered K1/K8 yield gains. | Raw K1 and meaningful goal specificity were not established; original promotion failed. Validation was previously exposed. V9.6 arms stopped at 500/250 updates; no equal-budget causal advantage. |

For denominators, checkpoints and qualifications see the [experiment map](docs/research_progression.md), [E015 report](docs/e015_latest_evaluation_20261012.md), [E016 report](docs/results/e016_global_pretraining.md), [E017 validation](docs/results/e017_v95_validation.md). V9.7 [engineering qualification](docs/results/e017_v97_engineering.md) and subsequent [initialization admission](docs/results/e017_v97_admission.md) are distinct stages; neither report establishes production efficacy. The [later arm A training record](docs/results_and_evidence.md) leaves the paired comparison unresolved.

## What is on this branch

- [Distance diffusion](src/protein_distance_diffusion/diffusion/) and [models](src/protein_distance_diffusion/models/): historical baselines, coordinate refinement, and selected E013/E015 denoiser components.
- [Sequence models](src/protein_sequence_generation/): independent causal Transformer plus E011 masked-context and E012 diagnostic utilities.
- [Joint geometry foundations](src/protein_joint_sac/): typed build contracts, signed Cα construction, transformed action densities and soft-target equations. This subset is **not the full SAC trainer**.
- [Tests](tests/), [configurations](configs/), original reports and an [integration provenance ledger](docs/publication/integration_sources.json).

Implemented, trained, evaluated and proposed are separate statuses in the [experiment map](docs/research_progression.md). Coupled E014/E015 runtime controllers, E016 training/oracle systems and E017 production campaigns remain on their [original branches](docs/publication/branches.md). No snapshot or experiment was merged wholesale.

## Methodology and limitations

Evaluation separates teacher-forced/native-prefix likelihood, noisy-input reconstruction, free generation, and filtered-controller outcomes. Split/identity provenance, train-only calibration, immutable checkpoints, paired comparisons and explicit failure gates are part of the research. Bootstrap intervals are conditional on the sampled identities and fitted model; they do not establish independence across protein families or training seeds. Later E017 records explicitly mark historical TEST access as unknown; this repository does not certify an untouched final test set.

Most later comparisons are bounded, sometimes use one training seed, and depend on private local artifacts. Development reuse limits independent confirmation. Cα geometry omits side chains and chemistry. Finite samples, novelty, language-model likelihood and fold-prediction confidence cannot substitute for experimental validation. Proposed future work is identified as proposed, never counted as an executed result.

## License and provenance

Original project code is MIT licensed; derived modules retain separate [third-party notices](THIRD_PARTY_NOTICES.md). ProteinMPNN/ProGen2 architecture compatibility does not grant a license to their weights or external datasets. The release adds synthetic fixtures and selected score columns. External weights and biological datasets remain separate. The [publication audit](docs/publication/audit.md) records what was checked and what remains uncertain. Original experiment history and the [2026-11-16 snapshot](https://github.com/simostocco/proteinGen/tree/2030c692e6ebb90ddff05a91746f29978217ca65) are preserved.
