# Experimental results and evidence

## E016 selection versus evaluation

E016 asked whether observing the backbone helps predict the next amino acid (AA) and whether explicit chemistry features improve local structure prediction. S1 and S2 used sequence alone. J1 and J2 also saw measured Cα coordinates up to the prediction site. Only J2 used explicit chemistry descriptors.

### Evaluation design

The **matched TEST panel was a length-stratified subset of TEST**. It drew 320 protein sequence identities from the 2,949 with complete structural observations. Each of five length bands contributed 64 identities (20–64, 65–128, 129–256, 257–384 and 385–500 residues). The evaluator sampled four distinct target positions per identity, giving 1,280 prefixes. Each prefix contains the residues preceding the target. Positions within one protein share context, so 1,280 predictions do not represent 1,280 independent proteins.

The evaluator used seed 4026, chose distinct protected groups within each band and used the first observation in sorted order for each joint identity. Each band therefore contributes one fifth of the mean score, regardless of how common that length is in TEST.

- **Primary** means the evaluation population associated with a model’s training design. S1, J1 and J2 used the joint-eligible panel. S2 used a panel of the same size sampled from the broader pool of 14,775 TEST identities.
- **Matched** means all four models scored the same target positions on the joint-eligible panel. For S2 this required a second evaluation of the same checkpoint.

Validation used the same sampling design on a separate partition. Before TEST, S1 and S2 selected the training checkpoint with the lowest primary validation residue loss. J1 and J2 minimized the sum of residue loss and normalized geometry loss on joint-eligible validation examples.

### Metrics and interpretation

**Residue negative log likelihood (NLL)** measures how much probability the model assigns to the correct next residue. Lower values in nats correspond to higher geometric mean probability. Perplexity is the exponential of mean NLL.

**Geometry NLL** measures the density assigned to the measured distance, bend and signed torsion given the correct next residue. The geometry loss averages the negative log densities of the components defined at each prefix, counts an empty prefix as zero and then averages over prefixes. A continuous density can exceed one, allowing negative NLL. Compare these losses only under the same units and coordinate conventions.

### S2 on two populations

The same S2 checkpoint had slightly higher loss on the joint-eligible subset in both partitions. The difference reflects which proteins and positions were scored.

| S2 amino-acid NLL (nats) | Primary, broader pool | Matched, joint-eligible |
|---|---:|---:|
| Validation at update 10,000 | 2.844294911623001 | 2.847687637805939 |
| TEST at selected update 10,000 | 2.8517893731594084 | 2.8622925996780397 |

Validation comes from `runs/S2/validation_10000.json` and `matched_validation_10000.json`. TEST fields are `models.S2.primary` and `models.S2.matched`. The two validation and two TEST panels have distinct identifiers. Both TEST views came from a single evaluation.

### Next-residue prediction across models

At 10,000 updates S2 had the lowest matched validation loss. On matched TEST, both joint models assigned higher probability on average to the observed residue than either sequence control. The TEST comparison uses the selected checkpoints, including an earlier one for S1. Each run covered 640,000 training decisions.

| Matched AA NLL (nats) from MATCHED_COMPARISONS.json | S1 | S2 | J1 | J2 |
|---|---:|---:|---:|---:|
| Equal 10,000-update validation | 2.867979 | 2.847688 | 2.848236 | 2.853900 |
| Selected update | 7,500 | 10,000 | 10,000 | 10,000 |
| Selected TEST | 2.871509 | 2.862293 | 2.832710 | 2.834547 |

### Local geometry with and without chemistry features

Given the correct next residue, J2 had lower mean geometry loss than J1 on the same TEST prefixes. Distance and torsion losses decreased, while bend and residue losses increased slightly. With one seed per model and different inputs, this comparison cannot establish a general chemistry advantage.

The [original finalizer](../research/e016/scaled_finalize.py.txt) reports the following additional TEST values in `FINAL_TEST_RESULTS.json` under `models.J1.primary` and `models.J2.primary`. The [source digest](publication/external_evidence.json) and panel hashes were checked against the retained file.

| Arm | AA perplexity | Mean geometry NLL | Distance NLL | Bend NLL | Signed torsion NLL |
|---|---:|---:|---:|---:|---:|
| J1 | 16.99144040710028 | -0.026173712469522457 | -1.4954225361205475 | -0.1305181633555754 | 1.6232217812468277 |
| J2 | 17.0226792289994 | -0.06259569711544713 | -1.5061964539392303 | -0.12421138646868998 | 1.5169007069236238 |

Each component column averages only the positions where that component is defined. The overall geometry score gives equal weight to prefixes, so it need not equal the arithmetic mean of the three columns.

### Conditional prediction and free generation

The [J1 continuation](results/e016_global_pretraining.md) evaluated the next residue given the measured backbone prefix. TRAIN and VALIDATION each used 2,947 distinct sequences with eight fixed predictions per sequence, including the first residue. Neither panel was TEST.

![J1 checkpoint perplexity on measured prefixes and the validation minus training NLL gap in nats](results/figures/TRAIN_VALIDATION_PERPLEXITY.png)

Over 30,000 additional updates, TRAIN perplexity fell from 10.906462 to 9.203208, while VALIDATION perplexity fell only from 15.865763 to 15.733081. The widening loss gap shows that most of the gain was on training examples. The model failed the separate free-generation evaluation.

In `e016_j1_bidirectional_multitask_20261019_v1/FINAL_SELECTION.json`, the best research checkpoint was at +10,000 updates. The selection procedure retained the parent model (zero additional updates).

### Sources for the comparison

[Scaled records](publication/scaled_e016.json) preserve full precision, panel hashes, selection protocol and checkpoint fingerprints. Under `e016_scaled10m_training_20261016_v1`, read `configs/FINAL_TEST_PROTOCOL.json` → `CHECKPOINT_SELECTIONS_FROZEN.json` → `FINAL_TEST_EVENT.json` → `FINAL_TEST_RESULTS.json`. The selection file records the pre-TEST state. Its hash binds the subsequent single event. The [publication correction](architecture.md) changed report serialization only.

## Representation and sequence controls

### Backbone reconstruction · E000–E010

These studies moved from distance matrices to coordinates. Improving local geometry did not guarantee a comparable improvement in the overall fold.

**E001 and E002 · Can the distances fit in three dimensions?** Classical multidimensional scaling fits coordinates to predicted distances. Lower stress means less relative distortion (dimensionless). Each point averages generated samples at the requested chain length in residues. Read the markers only. The [original plot](../scripts/compare_generated_ensemble_experiments.py) offsets the interval for the paired difference from the E002 mean, so the shading is not a confidence band for either model.

![Mean stress increases with chain length for both models and is lower for E002 at all five lengths](../reports/experiments/E002_stochastic_edm_spectral_loss/comparison_to_E001/figures/classical_mds_stress_vs_N.png)

Across [375 paired samples](../reports/experiments/E002_stochastic_edm_spectral_loss/comparison_to_E001/E002_VS_E001_REPORT.md), E002 had lower stress but larger errors between neighboring residues. This motivated the explicit adjacent-distance penalty in E003. E001 and E002 used different checkpoints (steps 160,166 and 169,181), so the comparison cannot isolate the spectral penalty.

**E010 · Does a local loss also improve global alignment?** Phase 4C added a penalty on short-range distances to a Cartesian objective. Both runs started from the same checkpoint and trained for 364 more updates. The bars show mean paired percentage reductions relative to the Cartesian control over 320 development identities and 960 conditions.

```mermaid
xychart-beta
    title "E010 Phase 4C · Effect of adding local loss"
    x-axis ["Local distance RMSE", "Aligned Cartesian error"]
    y-axis "Mean paired error reduction (%)" 0 --> 12
    bar [10.510, 0.314]
```

Mean local-distance RMSE improved by 10.510%. The mean paired improvement in Kabsch-aligned Cartesian RMSD was 0.314%, although alignment worsened for the longest chains. Kabsch alignment rotates and translates each prediction to minimize its coordinate error relative to the reference. These rigid motions preserve all internal pairwise distances.

Aligned RMSD (Å) takes the square root of the mean squared displacement per residue after alignment. The unaligned Cartesian training objective (Å²) instead averages squared errors over coordinate components within each protein, adds a small penalty for moving away from the input coordinates, then weights proteins equally. It rose slightly from 33.888416 to 33.954393 Å². The two measures differ in definition, units and aggregation. Their difference does not measure a change in internal distances.

Mean squared error (MSE) averages squared deviations. Its square root (RMSE) returns to the original units. Aligned root mean square deviation (RMSD) measures coordinate disagreement after superposition.

| Study and record | Observation | Interpretation |
|---|---|---|
| E000–E006 [timeline](experiment_timeline.md) | E000/E001 accepted 0/375 samples under the strict calibrated geometry criteria. Spectral, adjacent and triangle losses change different matrix errors. Feedback and richer features introduce sequence conditioning. | A finite symmetric matrix need not describe a backbone. Different optimization histories limit causal comparisons. |
| E007–E009 [decoder](e008_geometry_native_decoder.md), [prior](e009_bayesian_geometry_refiner.md) | Equivariant denoising left local errors. E008 had a corrected RMSE of 3.591 Å on a small training example, above the 0.5 Å target. | Fixing bond lengths alone was insufficient. Prior refinement remained diagnostic. |
| E010 [4B](e010_phase4b_forensic_closeout.md), [4C record](https://github.com/simostocco/proteinGen/blob/215fb5b3eb127f690b382adae1c1607979169a85/reports/experiments/E010_global_equivariant_expressivity/phase4c_local_auxiliary_v1/SUMMARY.md) | After 4B's local regression, 4C compared 364 updates per arm from the same start, execution `a91d3432`. Mean paired local improvement 10.510% (95% interval 10.104–10.929%), aligned Cartesian improvement 0.314% (0.206–0.423%). | 320 fixed development identities, 960 conditions. Longest stratum regressed 0.5706% in Cartesian error. The original test of how error varied with length failed. |

### Sequence context · E011–E012

The masked pilot could not isolate the effect of residue order. E012 instead predicted each residue using only the preceding sequence and target length.

Sequence cross-entropy (CE) averages the negative log probability of the correct residue. E012 includes special tokens in its output vocabulary, so its original CE and the residue-only bigram score use different probability spaces.

![E012 equal-protein validation cross-entropy at five checkpoints. Both panels reach their lowest recorded loss at 5,000 updates.](results/figures/e012_validation.svg)

Two fixed validation panels, each containing 2,048 protein sequences. The second panel, historically named 'Independent', was used as an additional evaluation set. Lower cross-entropy indicates better prediction.

Each point is a [recorded checkpoint](https://github.com/simostocco/proteinGen/blob/52fa7dcf8bc0546c3ef6a91e60bccc0c76e41180/reports/experiments/E012_causal_rope_sequence/continuation_2k_to_10k_v1/FINAL_REPORT.md). Sequences receive equal weight. The panel name does not guarantee family independence. Loss rose after 5,000 updates and remained above its starting value at 10,000. Greater sensitivity to residue order did not translate into better final prediction, which helps explain the need for sequence-only controls when testing structural context.

| Study and record | Observation | Interpretation |
|---|---|---|
| E011 [pilot](https://github.com/simostocco/proteinGen/blob/30b657be81cd7bd943918980812d68ecaa0778de/reports/experiments/E011_sequence_context_only/pilot_v1/FINAL_REPORT.md) | Implementation `429221ac`, 2,000 updates. Panel CEs 2.876863 and 2.880683. | S1-E could not distinguish the effect of residue order from differences in amino-acid composition. |
| E012 [score projections](../examples/historical_e012/sources.json), [protocol](e012_causal_rope_sequence.md) | From 5,000 to 10,000 updates equal-protein CE rose 2.880229 → 2.894097 primary and 2.889330 → 2.904614 independent. Final model minus bigram −0.000607 and +0.008007 nats. | [Reaggregate](../examples/README.md) original full-output scores. A canonical-only comparison needs logits. [Homology limitations](datasets_and_splits.md) apply. |
| E012 external `sequence_foundation/e012_large_corpus_warmstart_20m_20261013_v1/milestone_comparison.json` | Separate warm-start milestone CE 2.828854 primary and 2.830449 independent. | Different training history. This does not isolate a corpus effect. |

### Local and global structure · E013–E015

The later models tested whether better local reconstruction carried over to the whole chain. E015 had lower local error but higher aligned coordinate error than E007 in the recorded comparison.

| Study and record | Observation | Interpretation |
|---|---|---|
| E013 [closeout](e013_unconditional_equivariant_denoiser.md), E014 [scale study](https://github.com/simostocco/proteinGen/blob/053ec32dd256349a6ff8504a0f796167f5c1c727/docs/e014_unconditional_coordinate_v_scaleup.md) | E013 at 400 matched updates worsened local distance MSE 35.57%. Stage C failed. E014 did not proceed to full sampling. | These reconstruction tests cannot determine how free generation would behave. |
| E015 [later evaluation](e015_latest_evaluation_20261012.md), external `e007_e015_epoch1_comparison_v1` | At 230,132 exposures and t=250, E007 → E015 aligned RMSD 6.0747 → 6.3476 Å, local RMSE 2.5817 → 2.5248 Å. Separate same-start analysis reports adjacent-valid fraction 63.260% → 83.783%. | Different budgets and objectives. Failed positive controls leave designability inconclusive for both. |

## E017 constrained geometry

E017 explored whether reinforcement learning could guide generated structures toward specified geometric goals. K1 and K8 measure how many goals were met within one or eight attempts. Filtering candidates changes which outputs reach the evaluator, so filtered yield and raw policy performance answer different questions.

- **Policy comparison.** R3 ran 5,000 updates. The original final evaluation failed. The corrected evaluation is documented in `evaluation_repair_20261028_v1/STATISTICAL_PROMOTION_DECISION.md`. Across 16 identities and 32 goals, K1 rose 0/32 → 3/32, +9.375 percentage points (paired 95% interval 0–18.75). K8 rose 11/32 → 16/32. The lower bound for K1 included zero, so the data did not meet the criterion for adopting the policy.
- **Validation.** [V9.5](results/e017_v95_validation.md) expanded validation but reused development evidence. [V9.6](results/e017_v96_recommendation.md) stopped at unequal budgets. These studies leave goal specificity and independent replication unresolved.
- **Paired training.** [V9.7 engineering](results/e017_v97_engineering.md) and [admission](results/e017_v97_admission.md) precede the external `paired_production_20261031_v1` records. Arm A completed 5,000 updates with 77,214 completed and 2,786 aborted trajectories. The available arm B status records update zero. A status snapshot cannot establish the final outcome. No paired efficacy conclusion follows.

## Supporting records

The [experiment index](research_progression.md) links each stage to its implementation. The [source inventory](publication/integration_sources.json) and [external file hashes](publication/external_evidence.json) identify the records behind the tables, including E007 and E010 files held outside Git. The [reproducibility guide](reproducibility.md#pending-evidence-reconciliation) notes the status of the manuscript comparison.
