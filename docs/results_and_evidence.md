# Results and evidence register

The tables below summarize recorded experiments. Each comparison depends on its evaluation population, input features and checkpoint selection rule. Follow the [experiment index](research_progression.md) for all E000–E017 branches, the [selected imports](publication/integration_sources.json) for original report digests and the [external inventory](publication/external_evidence.json) for local evidence fingerprints, including E007 and E010 records held outside Git. External fingerprints let a holder verify the source bytes. They do not reproduce the experiment. See [evidence limitations](handoff.md#pending-evidence-reconciliation) for the status of manuscript comparisons.

## Representation and sequence controls

| Study and record | Observation | Interpretation |
|---|---|---|
| E000–E006 [timeline](experiment_timeline.md) | E000/E001 strict calibrated acceptance 0/375. Spectral, adjacent and triangle losses change different matrix errors. Feedback and richer features introduce sequence conditioning. | A finite symmetric matrix need not describe a backbone. Different optimization histories limit causal comparisons. |
| E007–E009 [decoder](e008_geometry_native_decoder.md), [prior](e009_bayesian_geometry_refiner.md) | Equivariant denoising left local errors. E008 corrected tiny overfit RMSE 3.591 Å missed the 0.5 Å gate. | Fixing bond lengths alone was insufficient. Prior refinement remained diagnostic. |
| E010 [4B](e010_phase4b_forensic_closeout.md), [4C record](https://github.com/simostocco/proteinGen/blob/215fb5b3eb127f690b382adae1c1607979169a85/reports/experiments/E010_global_equivariant_expressivity/phase4c_local_auxiliary_v1/SUMMARY.md) | After 4B's local regression, 4C compared 364 updates per arm from the same start, execution `a91d3432`. Mean paired local improvement 10.510% (95% interval 10.104–10.929%), aligned Cartesian improvement 0.314% (0.206–0.423%). | 320 fixed development identities, 960 conditions. Longest stratum regressed 0.5706% in Cartesian error. The legacy length-slope test failed despite short-run success. |
| E011 [pilot](https://github.com/simostocco/proteinGen/blob/30b657be81cd7bd943918980812d68ecaa0778de/reports/experiments/E011_sequence_context_only/pilot_v1/FINAL_REPORT.md) | Implementation `429221ac`, 2,000 updates. Panel CEs 2.876863 and 2.880683. | S1-E inconclusive. Donor effects can reflect composition. Ordered-context advantage unestablished. |
| E012 [score projections](../examples/historical_e012/sources.json), [protocol](e012_causal_rope_sequence.md) | From 5,000 to 10,000 updates equal-protein CE rose 2.880229 → 2.894097 primary and 2.889330 → 2.904614 independent. Final model minus bigram −0.000607 and +0.008007 nats. | [Reaggregate](../examples/README.md) original full-output scores. A canonical-only comparison needs logits. [Homology limitations](datasets_and_splits.md) apply. |
| E012 external `sequence_foundation/e012_large_corpus_warmstart_20m_20261013_v1/milestone_comparison.json` | Separate warm-start milestone CE 2.828854 primary and 2.830449 independent. | Different training history. This does not isolate a corpus effect. |
| E013 [closeout](e013_unconditional_equivariant_denoiser.md), E014 [scale study](https://github.com/simostocco/proteinGen/blob/053ec32dd256349a6ff8504a0f796167f5c1c727/docs/e014_unconditional_coordinate_v_scaleup.md) | E013 at 400 matched updates worsened local distance MSE 35.57%. Stage C failed. E014 diagnostics kept full sampling closed. | Neither failed reconstruction gates nor incomplete numerical replay establish free-generation collapse. |
| E015 [later evaluation](e015_latest_evaluation_20261012.md), external `e007_e015_epoch1_comparison_v1` | At 230,132 exposures and t=250, E007 → E015 aligned RMSD 6.0747 → 6.3476 Å, local RMSE 2.5817 → 2.5248 Å. Separate same-start analysis reports adjacent-valid fraction 63.260% → 83.783%. | Different budgets and objectives. Failed positive controls leave designability inconclusive for both. |

## E016 selection versus evaluation

[Scaled records](publication/scaled_e016.json) preserve full precision, panel hashes, selection protocol and checkpoint fingerprints. Under `e016_scaled10m_training_20261016_v1`, read `configs/FINAL_TEST_PROTOCOL.json` → `CHECKPOINT_SELECTIONS_FROZEN.json` → `FINAL_TEST_EVENT.json` → `FINAL_TEST_RESULTS.json`. The selection file records the pre-TEST state. Its hash binds the subsequent single event. The [publication correction](architecture.md) changed report serialization only.

| S2 amino-acid NLL (nats) | Primary, broader pool | Matched, joint-eligible |
|---|---:|---:|
| Validation at update 10,000 | 2.844294911623001 | 2.847687637805939 |
| TEST at selected update 10,000 | 2.8517893731594084 | 2.8622925996780397 |

Validation comes from `runs/S2/validation_10000.json` and `matched_validation_10000.json`. TEST fields are `models.S2.primary` and `models.S2.matched`. Four distinct panels each use 64 identities per length band across five bands and four prefixes per identity (320 identities, 1,280 prefixes). **Primary validation selected S2.** Both TEST views belong to the same event. Keep any later discrepant value separate until its population and provenance are known.

| Matched AA NLL from MATCHED_COMPARISONS.json | S1 | S2 | J1 | J2 |
|---|---:|---:|---:|---:|
| Equal 10,000-update validation | 2.867979 | 2.847688 | 2.848236 | 2.853900 |
| Selected update | 7,500 | 10,000 | 10,000 | 10,000 |
| Selected TEST | 2.871509 | 2.862293 | 2.832710 | 2.834547 |

S1 used minimum milestone validation AA NLL. J1/J2 used matched AA plus normalized geometry NLL. All arms saw 640,000 decisions. J models condition on native prefix coordinates. S2 had broader training eligibility. This single-seed comparison is descriptive.

The [original finalizer](../research/e016/scaled_finalize.py.txt) reports the following additional TEST values in `FINAL_TEST_RESULTS.json` under `models.J1.primary` and `models.J2.primary`. The [source digest](publication/external_evidence.json) and panel hashes were checked against the retained file.

| Arm | AA perplexity | Mean geometry NLL | Distance NLL | Bend NLL | Signed torsion NLL |
|---|---:|---:|---:|---:|---:|
| J1 | 16.99144040710028 | -0.026173712469522457 | -1.4954225361205475 | -0.1305181633555754 | 1.6232217812468277 |
| J2 | 17.0226792289994 | -0.06259569711544713 | -1.5061964539392303 | -0.12421138646868998 | 1.5169007069236238 |

Mean geometry NLL first averages active components within each prefix, then averages over prefixes. Each individual column uses only its active positions. Continuous densities can exceed one, so negative NLL is possible. J2 had lower mean geometry NLL and slightly higher AA NLL than J1 on this panel. These data do not establish a general chemistry advantage or reliable free generation.

In a separate [J1 continuation](results/e016_global_pretraining.md), 30,000 additional updates improved validation PPL 15.865763 → 15.733081 but failed the generation safeguard. In `e016_j1_bidirectional_multitask_20261019_v1/FINAL_SELECTION.json`, best research update +10,000 coexists with selected new updates zero. The parent was retained.

## E017 constrained geometry

- R3 ran 5,000 updates. Preserve the original final-evaluation failure alongside the later `evaluation_repair_20261028_v1/STATISTICAL_PROMOTION_DECISION.md`. Across 16 identities and 32 goals, K1 rose 0/32 → 3/32, +9.375 percentage points (paired 95% interval 0–18.75). K8 rose 11/32 → 16/32. The K1 lower bound failed the strict positive gate. Promotion remained NO-GO.
- [V9.5](results/e017_v95_validation.md) expanded validation but reused development evidence. [V9.6](results/e017_v96_recommendation.md) stopped at unequal budgets. Neither settles meaningful goal specificity or independent efficacy.
- [V9.7 engineering](results/e017_v97_engineering.md) and [admission](results/e017_v97_admission.md) precede the external `paired_production_20261031_v1` records. Arm A completed 5,000 updates with 77,214 completed and 2,786 aborted trajectories. The available arm B status records update zero. A status snapshot cannot establish the final outcome. No paired efficacy conclusion follows.
