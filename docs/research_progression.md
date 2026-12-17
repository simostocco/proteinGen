# Experiment map and evidence boundaries

Use this map to find the research question, implementation and outcome for each experiment. See [measurements and qualifications](results_and_evidence.md), [population definitions](datasets_and_splits.md) and [model registry](architecture.md).

Start with the [E016 implementation](architecture.md#e016-scaled-comparison), [forward pass](../examples/README.md#e016-forward-pass) and [matched outcomes](results_and_evidence.md#e016-selection-versus-evaluation). The chronology below explains the controls and the later RL work.

## Why the questions changed

E000–E004 asked whether diffusion and relational constraints could make pairwise distances mutually consistent. Local failures and reflection ambiguity motivated sequence feedback and richer features (E005–E006), then direct coordinate generation, constrained decoding and refinement (E007–E010). Local gains and Cartesian fit could move in opposite directions.

E011 removed geometry to isolate residue context. E012 removed right-hand context to test causal prediction against cheap count models. In parallel E013–E015 revisited structural quality through equivariance, capacity and multiscale parity. The persistence of local versus global trade-offs motivated evaluating both sequence and internal-coordinate likelihood in E016. When native-prefix scores failed to predict rollout quality, E017 examined whether a constrained controller could steer geometry. Yield, specificity and biological validity require separate evidence.

## Experiment index

See the [script guide](../scripts/README.md) for historical entry points and the [examples](../examples/README.md) for supported tools.

The [historical timeline](experiment_timeline.md) includes runs and variants within each experiment. The [branch inventory](publication/branches.md), [source records](publication/integration_sources.json) and [E016 file hashes](publication/e016_sources.json) identify the original revisions.

| Experiment | Question / architecture | Executed evidence and interpretation | Authoritative location |
|---|---|---|---|
| E000 | Length-conditioned distance diffusion | Baseline trained/evaluated; finite matrices, 0/375 strict calibrated geometry acceptance. | [U-Net](../src/protein_distance_diffusion/models/unet.py) and [training settings](../configs/train_recovered_full_v.yaml) |
| E001 | Symmetric axial attention | Trained/evaluated; selected global metrics improve, strict validity still zero. Histories differ, so not a controlled causal estimate. | [Axial attention](../src/protein_distance_diffusion/models/attention.py) and [settings](../configs/train_recovered_full_v_axial_e001.yaml) |
| E002 | Spectral Euclidean distance-matrix regularization | Trained/evaluated; improved global realizability trades off with adjacent geometry. | [Spectral loss](../src/protein_distance_diffusion/training/physical_auxiliary.py) and [settings](../configs/train_recovered_full_v_axial_edm_e002_full.yaml) |
| E003 | Adjacent-distance auxiliary loss | Trained/evaluated; modest local gains with spectral/triangle regression; not promoted. | [Adjacent loss](../src/protein_distance_diffusion/training/physical_auxiliary.py) and [settings](../configs/train_recovered_full_v_axial_edm_chain_e003_full.yaml) |
| E004 | Triangle multiplication | Trained/evaluated; relational consistency improves without establishing protein-like traces. | [Triangle updates](../src/protein_distance_diffusion/models/attention.py) and [settings](../configs/train_recovered_full_v_axial_edm_triangle_e004_full.yaml) |
| E005 | Sequence/geometry feedback | Implemented and bounded training; structural utility remains ambiguous. | [Co-design model](../src/protein_distance_diffusion/models/codesign.py) |
| E006 | Rich backbone features and scratch sequence prior | Data/provenance infrastructure implemented; contextual usefulness and definitive joint Stage B not established. | [Rich co-design model](../src/protein_distance_diffusion/models/rich_codesign.py) |
| E007 | Equivariant coordinate diffusion | Denoising learned; sampling/local geometry limitations. Later matched full-scale run is a separate lineage. | [Coordinate U-Net](../src/protein_distance_diffusion/models/equivariant_pair_coordinate_unet.py), later control `e007_matched_fullscale_v1` |
| E008 | Fixed-bond internal-coordinate decoder | Corrected tiny-overfit RMSE 3.591 Å fails 0.5 Å gate. | [Kinematic decoder](../src/protein_distance_diffusion/models/e008_kinematic_decoder.py) |
| E009 | Bayesian geometry-prior refinement | Bounded diagnostics, not a validated generalizing refiner. | [Bayesian refiner](../src/protein_distance_diffusion/models/e009_bayesian_refiner.py) |
| E010 | Global equivariant refinement and teacher/student diagnostics | Phase 4B trained/evaluated; Cartesian/local conflict. Phase 4C improved both paired means in a matched short continuation. Later feasibility and observability studies do not establish a deployable student. | [Refiner](../src/protein_distance_diffusion/models/e010_global_equivariant.py), [frozen auxiliary](e010_local_geometry_auxiliary.md), [observability](e010_student_direction_observability_v1.md); `e010-phase4c-local-auxiliary`. Divergent hybrid/KKT studies remain on `e010-phase4d-hybrid-local-global`. |
| E011 | Geometry-free masked context controls | The bounded S1 pilot was inconclusive. | [Report](e011_sequence_context_only.md), [masked model](../src/protein_sequence_generation/context.py); `e011-sequence-context-only`. |
| E012 | Causal RoPE sequence model | Implemented and trained through bounded continuation; likelihood/context protocols and retrospective generalization audit. Continuation worsened both panel CEs. A separate warm-start milestone improved the recorded scores. | [Transformer](../src/protein_sequence_generation/model.py), [runner](../scripts/run_e012_causal_rope.py), [protocol](e012_causal_rope_sequence.md), [audit](e012_generalization_audit.md); `e012-causal-rope-sequence`. |
| E013 | Unconditional equivariant coordinate denoiser | Implemented/trained; bounded v-only result closes failed structural gates. | [Denoiser](../src/protein_distance_diffusion/models/e013_unconditional_equivariant_denoiser.py), [report](e013_unconditional_equivariant_denoiser.md); `e013_unconditional_se3_coordinate_generator_v1`. |
| E014 | Coordinate capacity scale-up | Implemented and evaluated under recorded exposure; exposure and hardware contention complicate interpretation. | [Capacity model](https://github.com/simostocco/proteinGen/blob/053ec32dd256349a6ff8504a0f796167f5c1c727/src/protein_distance_diffusion/models/e014_capacity.py), later matched E007 branch. |
| E015 | Typed multiscale parity and self-conditioning | Implemented/trained/evaluated; local polymer improvement, immature global folds. | [Parity model](../src/protein_distance_diffusion/models/e015_multiscale_parity_denoiser.py), [durable evaluation](e015_latest_evaluation_20261012.md); `e015_integrated_multiscale_parity_selfconditioned_v1`. Selected model/loss/EMA/PCGrad/self-conditioning primitives on integration branch. |
| E016 | Joint autoregressive amino acids and signed internal geometry; BC/SAC foundations and reward audits | Scaled S1/S2/J1/J2 and later continuations ran. Better native-prefix likelihood does not imply improved free generation; +30k continuation rejected. Biological reward reliability is not certified. | [Scaled source and contracts](architecture.md#e016-scaled-comparison), [J1 continuation report](results/e016_global_pretraining.md); [models and geometry](../src/protein_joint_sac/) and [training and evaluation snapshots](../research/e016/). |
| E017 | Frozen-reference constrained geometry post-training | R3 ran 5,000 updates/80,000 attempts; the original evaluation failed and the repaired analysis retained NO-GO. Expanded V9.5 validation supports some yield gains, not independent replication or established meaningful goal control. V9.6 stopped asymmetrically. | [R3 source](https://github.com/simostocco/proteinGen/tree/91576ff071bd42a07f4306bc315b496d22d5a3bf); [V9.5](results/e017_v95_validation.md), [V9.6](results/e017_v96_recommendation.md). |

## Latest E017 state

The expanded V9.5 validation used 768 identities and 1,536 primary goals. Filtered K1 improved by 1.758 percentage points (95% interval 0.260–3.190), but the original promotion expression remained false. Previously selected validation identities are development evidence, not independent replication. Attempts, completed chains, filtered outcomes and raw policies must not be conflated.

V9.6 arm A stopped at 500 updates/8,000 attempts and B at 250/4,000. One seed per arm and unequal budgets do not establish token-versus-extra-training causality. Later records mark historical TEST exposure **unknown**, superseding any assumption that an intact final holdout has been certified.

V9.7's [engineering report](results/e017_v97_engineering.md) precedes its [initialization admission](results/e017_v97_admission.md). The admission report covers 4,096 candidates with no production updates at that point. [Later external records](results_and_evidence.md) confirm arm A training only. No complete paired result was verified.

## Reading the evidence

“Implemented” means source exists. “Trained” requires a recorded optimizer run. “Evaluated” requires a specified population/protocol and saved result. “Proposed” means no execution evidence is claimed. Synthetic test passes establish software properties, not biological quality. The [provenance ledger](publication/integration_sources.json) distinguishes original records from copies with local paths removed. It records source names and hashes. The integration did not rerun the experiments.
