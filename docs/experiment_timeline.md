# ProteinGen research timeline

The work began with a question about representation. Could a model describe a protein backbone by predicting the distance between every pair of residues? The investigation later split into studies of three-dimensional geometry and amino-acid context. **E016 brought these studies together** by predicting the next residue and its local structure from a growing chain. E017 explored whether the generation process itself could be steered.

Experiment numbers identify research questions. Some studies continued while others began. The [experiment index](research_progression.md#experiment-index) maps each question to its implementation.

## From pairwise distances to chains · August–September 2026

### E000 · A length-conditioned baseline

The first diffusion model learned to reverse noise added to a matrix of distances between alpha-carbon atoms (Cα). Given only a requested chain length, it generated a new matrix without a reference structure to reconstruct. The epoch-8 model captured some local statistics and produced diverse finite samples. Yet the distances often could not coexist in three dimensions. Longer chains tended to be too compact.

### E001 · Sharing information across the matrix

Every distance in a row refers to the same residue. Symmetric axial attention let the model combine information along rows and columns while preserving the symmetry of the matrix. The [paired evaluation](../reports/experiments/E001_symmetric_axial_attention/comparison_to_E000/E001_VS_E000_REPORT.md) found smaller global inconsistencies for the selected E001 model. Training histories differed, and neither model met the strict geometry criteria. Attention alone had left the three-dimensional constraint implicit.

### E002 · Testing whether distances fit in space

A valid distance matrix determines a matrix of coordinate inner products. For a three-dimensional structure, that matrix should have no negative eigenvalues and at most three positive ones. E002 added a [spectral penalty](../reports/experiments/E002_stochastic_edm_spectral_loss/E002_FINAL_REPORT.md) for departures from this pattern. Global consistency improved, but distances along the chain became less accurate. Two different responses to this trade-off followed.

### E003 · Emphasizing adjacent residues

One approach added an explicit penalty for errors between consecutive Cα atoms. The [comparison](../reports/experiments/E003_adjacent_chain_geometry/E003_FINAL_REPORT.md) found a modest improvement in adjacent distances alongside worse spectral and triangle errors. Giving one set of distances extra weight could leave the rest of the matrix less consistent.

### E004 · Relating pairs through a third residue

The other approach returned to the E002 model and added a symmetric triangle update. For a pair of residues, the model could combine information about how both related to a third residue. Projecting the outputs into three dimensions required smaller corrections than for E002. Even after projection, successive Cα atoms were often too close together.

A further ambiguity is inherent to distances. A chain and its mirror image have the same distance matrix. The next studies explored two additional sources of information, the amino acids associated with the chain and the spatial arrangement of the coordinates themselves.

## Connecting sequence and geometry

### E005 · Exchanging information between two models

A sequence predictor was connected to the E004 distance model. Learned gates controlled how much information passed in each direction. Disabling the geometry inputs provided a sequence-only comparison. Pairing these inputs required mapping the residues declared in a structure file to those with coordinates and to the rows of the distance matrix. Missing residues could shift that mapping.

The [bounded pilot](../configs/e005_sequence_geometry_codesign_bounded_pilot.yaml) and later diagnostics tested masked residue prediction under different geometry inputs. The structural benefit remained unclear. A more informative sequence representation and a test of what the sequence model learned independently became important.

### E006 · Testing the sequence model independently

E006 introduced richer backbone features and trained a sequence model from scratch before attempting joint training. The V4 context test found that the model largely reproduced amino-acid frequencies. A better average prediction score alone could therefore give a misleading impression of how much residue order mattered. Further comparisons changed how the training loss rewarded useful context. The short V6 pilot did not establish a sequence model suitable for the full joint study.

## Generating and refining coordinates

### E007 · Predicting positions directly

E007 initially considered coupling the E004 matrices to a pretrained sequence model. A separate structural approach within E007 changed the object being generated. The [coordinate model](../configs/e007_coordinate_generator_v1.yaml) denoised Cα positions directly, with predictions designed to move consistently when the input was rotated or translated. Distances computed from those positions necessarily fit in three dimensions.

This resolved the problem of mutually incompatible distances, but a set of points can still make a poor chain. Denoising improved while local spacing and sampling remained problematic. E008 tested whether the decoder itself could enforce plausible spacing.

### E008 · Fixing the distance between neighbors

With the E007 generator frozen, a [small decoder](e008_geometry_native_decoder.md) predicted changes in angles and torsions and rebuilt the chain at fixed 3.8 Å spacing. Even on a small training example, the reconstructed coordinates missed the accuracy target. Fixing every step length could not ensure that successive turns led to the right overall shape.

### E009 · Learning a range of plausible geometries

The [Bayesian refiner](e009_bayesian_geometry_refiner.md) fitted distributions of bond lengths, bends and signed torsions from training structures. A graph network proposed corrections using both sequence neighbors and nearby points in space. In a small controlled fit, the coordinate-only objective had lower aligned error than the comparison objective. The test left open how to combine a global structural target with local preferences.

### E010 · Measuring local and global changes together

The global refiner adjusted the whole trace. In Phase 4B, the coordinates agreed more closely with the reference after alignment, yet distances between nearby residues became less accurate. Changing the weights of the noise conditions only partly resolved the conflict. A separate loss on residues one, two and three positions apart offered a way to measure the local objective directly.

In Phase 4C, two runs started from the same model. Adding the local loss improved both average errors over a short run, although alignment worsened for the longest group. A parallel study tested whether a smaller model could infer useful corrections from the available inputs. Similar inputs sometimes required opposite corrections. The [direction study](e010_student_direction_observability_v1.md) found no tested context addition sufficient to resolve that ambiguity.

## Parallel investigations of context and scale · October 2026

E011 and E012 began on 5–6 October while E010 refinement was still under study. E013–E015 followed on the structural side from 8 to 12 October. The coordinate work also continued independently. These lines addressed different prediction tasks, so their scores cannot be read as a single progression in performance.

### E011 · Recovering a missing residue

A masked Transformer predicted a hidden residue from the amino acids on both sides, without coordinates. Changing the surrounding sequence tested whether the model used order beyond overall composition. The [completed pilot](https://github.com/simostocco/proteinGen/blob/30b657be81cd7bd943918980812d68ecaa0778de/reports/experiments/E011_sequence_context_only/pilot_v1/FINAL_REPORT.md) could not separate these effects conclusively. Generation poses a narrower question because the residues to the right do not yet exist.

### E012 · Predicting from the preceding sequence

A [causal Transformer](e012_causal_rope_sequence.md) used only preceding residues and the requested length. Simple frequency and short-context models provided reference predictions. Extending training from 5,000 to 10,000 updates increased prediction loss on both validation panels. A later run initialized from a larger corpus recorded lower losses, but its training history differed. The comparison showed why a sequence baseline and a clear definition of available context mattered for joint prediction.

### E013 · Isolating structure prediction

The [structure-only denoiser](e013_unconditional_equivariant_denoiser.md) combined scalar features with vectors that rotate with the chain. This allowed a test of coordinate reconstruction without amino-acid input. At the same update count, the model trained on the diffusion velocity objective had larger local distance errors than its control. A short run could not distinguish a limitation of the representation from insufficient model capacity or training.

### E014 · Scaling the denoiser

The [larger coordinate model](https://github.com/simostocco/proteinGen/blob/053ec32dd256349a6ff8504a0f796167f5c1c727/docs/e014_unconditional_coordinate_v_scaleup.md) received more training across the full population. It learned useful corrections at low and moderate noise. At high noise, direct estimates of clean coordinates could shrink severely. The study also examined partial generation trajectories. Full sampling was not run, so the direct estimates alone cannot establish how a completed chain would behave.

### E015 · Representing local shape and handedness

E015 passed information between several spatial scales, distinguished features that change under reflection and reused previous predictions during denoising. In the [sampling study](e015_latest_evaluation_20261012.md), local geometry improved consistently across the tested lengths. Evidence for coherent global folds was weaker. A separate comparison revisited E007 at a comparable amount of training. It also showed that lower local error need not mean better global alignment.

## E016 · Joint sequence–structure prediction

In mid-October, the central study changed the question from reconstructing a whole chain to predicting its next step. Would measured backbone geometry add information beyond the preceding amino acids? Could the same representation also describe the next local movement?

Four Transformers separated several comparisons. S1 used sequence alone on proteins with complete structural observations. S2 extended sequence training to a broader population. J1 added the observed Cα trace and a second prediction task. J2 also supplied explicit chemical properties of each residue. The joint models first scored the next amino acid, then predicted a distribution over distance, bend and signed torsion given a residue choice.

Checkpoints were selected on validation data. All four models were then compared at identical positions on a length-stratified subset of TEST. The joint models assigned higher probability on average to the observed next residue. J2 improved the geometry score relative to J1 without a corresponding improvement in residue prediction. These were single-seed comparisons with different inputs and objectives.

The [J1 follow-up](results/e016_global_pretraining.md) exposed a practical distinction. Further training improved likelihood on measured prefixes, but the model failed its free-generation evaluation. A generated chain must build on its own earlier choices. This motivated testing whether explicit geometric goals could guide those choices. The [architecture](architecture.md#e016-scaled-comparison) and [evaluation results](results_and_evidence.md#e016-selection-versus-evaluation) document the implementation and comparisons.

## E017 · Exploratory reinforcement learning

Later in October, E017 investigated whether a policy could steer generated geometry toward a requested goal while remaining close to a fixed reference model. Implementation, training and evaluation included comparisons of raw attempts with candidates selected by filtering. Some filtered outcomes improved, but selection can raise yield without improving the underlying policy.

The broader program could not be completed within the available project timeframe. The [recorded comparisons](results_and_evidence.md#e017-constrained-geometry) leave the independent effect of reinforcement learning and reliable control of specific goals unresolved.

---

## Selected technical records

For the original protocols, see revision `9f329c6250535edffe70aa46fb451eba5aca7ced` in `docs/experiment_timeline.md`.

### E000 evaluation inputs

- Training manifest: `data/full/splits_recovered_all_structures/train.parquet`
- Validation manifest: `data/full/splits_recovered_all_structures/validation.parquet`
- Test manifest: `data/full/splits_recovered_all_structures/test.parquet`
- Normalization: `data/full/processed_recovery/normalization_train.json`
- Training configuration: `configs/train_recovered_full_v.yaml`
- Split family grouped by sequence similarity and PDB entry. See [dataset limitations](datasets_and_splits.md).
- Selected checkpoint `outputs/recovered_full_b2_v/checkpoints/final_validation_selected.pt`

| Length bin | Samples | Effective training weight |
| --- | ---: | ---: |
| 20-64 | 24,111 | 7,495 |
| 65-128 | 79,991 | 24,993 |
| 129-192 | 58,365 | 19,471 |
| 193-256 | 49,446 | 19,763 |
| 257-320 | 26,469 | 11,172 |
| 321-384 | 17,007 | 6,653 |
| 385-448 | 10,476 | 4,670 |
| 449-500 | 4,920 | 2,332 |

The longest bin represented 1.8169% of training samples. The evaluation compared validity, distribution matching, diversity and approximate novelty by length. Novelty used descriptor retrieval followed by refined comparison against training candidates. The 320 real controls were distributional references. The 375 generated samples were evaluated without repair.

At `2026-08-31T06:55:24.198454+00:00`, all generated samples were numerically valid and distinct under the chosen thresholds. None met the empirical geometry criteria calibrated from the 99th percentile of matched controls. The older `edm_compatible` heuristic accepted 12/375, all at N=64. Those samples still had triangle violations, negative eigenvalue mass around 0.03–0.05 and rank-three residual around 0.04–0.10. The relationship between checker or diamond motifs and geometry scores was unresolved. Raw inputs remained unchanged.

### E004 projection and sequence pairing

The projection study used classical multidimensional scaling to fit three-dimensional coordinates to distances. It compared 375 E002 samples, 375 E004 samples and 320 real controls across 25 corruption-calibration cells. The final validation checkpoint had SHA-256 `59db27a3dbecbc199cb20065e1263ad0cec12b3553cca1a263429f890b38ea86`. Raw inputs remained unchanged.

The mean reduction in root mean square projection error ranged from 0.0571 Å at N=64 to 1.3476 Å at N=500. The permissive 4 Å envelope calibrated on corrupted real structures admitted 81% at N=128, 1% at N=256 and none at N=384 or 500. Projected adjacent spacing remained around 3.21–3.39 Å with median adjacent error around 0.79–0.91 Å. A low rank-three residual alone cannot rule out negative eigenvalues or establish foldability.

The [pairing study](sequence_geometry_codesign_readiness.md) distinguished the declared sequence, residues with coordinates and distance-matrix indices. The input inventory covered 223,709 mmCIF files and 506,919 merged rows. The protocol distinguished a manifest check, a 250-source stratified pilot and a planned full-source pass. The Distance-AF interface supported FASTA export, one-based Cα restraints and held-out comparisons. The proposed E002 and E004 runs required a sequence source. Agreement with restraints used for optimization is partly circular. Independent evaluation requires withheld distances and controls. The interface alone provided no folding result.

### E005 model dimensions

The sequence and feedback layers added 929,816 parameters to the 7,582,833-parameter E004 model, giving 8,512,649 in total. The implementation supported sequence-only, learned-gating and forced-conditioning modes, deterministic conditioning dropout and explicit residue and pair masks. The sequence-only mode disabled every geometry route.

### E010 diagnostic comparisons

**Phase 4B, 2026-10-02.** Training covered 98,280 examples and 1,092 updates. All 129 refiner tensors changed. At all three evaluations the gain on real structures was insufficient. The final paired improvement in aligned coordinate error (RMSD) was 1.2499%, while the mean improvement in local distances was −14.0092%. Malformed archives were excluded. Gradient calculations and small optimizer steps confirmed that the two objectives conflicted. Noise condition 450 dominated the update when the three conditions had equal weight. The panels did not establish how this effect scales with length. The refiner treats reflections symmetrically and has no preference for handedness. See the [Phase 4B report](e010_phase4b_forensic_closeout.md).

**Condition weights, 2026-10-05.** The [weighting study](e010_condition_weight_counterfactual.md) kept the checkpoint and examples fixed. Relative to equal weights, CF1 `(5/12,5/12,1/6)` retained 89.00% of the predicted decrease in Cartesian loss and reduced predicted local harm by 37.62% (classification W2). CF2 `(11/24,11/24,1/12)` reversed the direction of all three aggregate local derivatives in training, but retained only 66.26% of Cartesian improvement against a 70% requirement (X4). Development mean squared local error still increased slightly. Condition 250 dominated the raw gradient projection for CF2. Independent copies confirmed the responses at alpha=0.01.

**Local objective, 2026-10-05.** The [local objective study](e010_local_geometry_auxiliary.md) restored equal condition weights and included residue separations of one, two and three positions. The training-only rule selected kappa=0.50 and lambda=0.06719407652184162. Using the saved Adam optimizer history, the predicted Cartesian decrease was 117.98% of the reference. Mean local derivatives were -0.147686 on training and -0.140530 on development. All three separations improved in aggregate. Independent checks at alpha=0.01 confirmed improvement on both objectives. This result (L1) applies to the fixed panels. Cartesian error at condition 50 and local error for short chains still regressed.
