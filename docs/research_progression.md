# Research progression from E000 to E017

**E016 is the main contribution.** It connects two lines of investigation. The structural models examined whether a chain could be represented consistently at local and global scales. The sequence models examined what could be predicted from amino-acid context alone. E016 brought both signals into a single next-step prediction task. E017 explored what happens when the model must act on its own predictions.

## Experiment index

The index groups experiments by question. The [timeline](experiment_timeline.md) explains when the studies overlapped. Each row points to an implementation or its original record.

### Distance matrices and sequence feedback

| Experiment | Question | Method, finding and next question | Code and evidence |
|---|---|---|---|
| E000 | Can length alone guide backbone generation? | A diffusion model learned pairwise distances. Its outputs were finite, but none of 375 met the strict geometry criteria. The next test gave each residue more information about the rest of the chain. | [U-Net](../src/protein_distance_diffusion/models/unet.py) and [training settings](../configs/train_recovered_full_v.yaml) |
| E001 | Can distant residue pairs share information? | Symmetric attention along matrix rows and columns improved several global measures in the selected models. Strict acceptance remained zero, motivating a direct constraint on three-dimensional consistency. | [Axial attention](../src/protein_distance_diffusion/models/attention.py) and [settings](../configs/train_recovered_full_v_axial_e001.yaml) |
| E002 | Can the distances fit in three dimensions? | A penalty on the matrix spectrum improved global consistency while distances between neighbors deteriorated. E003 tested a local penalty and E004 explored a different way to combine pairs. | [Spectral loss](../src/protein_distance_diffusion/training/physical_auxiliary.py) and [settings](../configs/train_recovered_full_v_axial_edm_e002_full.yaml) |
| E003 | Would a penalty on neighboring distances help? | An extra loss modestly improved adjacent spacing, but global and triangle errors grew. This highlighted the value of testing relations among several distances together. | [Adjacent loss](../src/protein_distance_diffusion/training/physical_auxiliary.py) and [settings](../configs/train_recovered_full_v_axial_edm_chain_e003_full.yaml) |
| E004 | Can a third residue help predict a pair? | Triangle updates made the matrices easier to approximate with coordinates. Projected chains still had compressed spacing. Sequence information offered a separate source of constraints. | [Triangle updates](../src/protein_distance_diffusion/models/attention.py) and [settings](../configs/train_recovered_full_v_axial_edm_triangle_e004_full.yaml) |
| E005 | Does sequence help interpret noisy geometry? | Gates controlled feedback between masked residue prediction and distance denoising. Limited training left the structural benefit unclear. Richer local features and a separate sequence model could help identify what each input contributed. | [Co-design model](../src/protein_distance_diffusion/models/codesign.py) |
| E006 | What does the sequence model learn on its own? | E006 introduced richer backbone features. The V4 sequence model trained from scratch largely reproduced amino-acid frequencies. Later pilot comparisons did not establish reliable contextual learning. This motivated examining alternative sequence priors. | [Rich co-design model](../src/protein_distance_diffusion/models/rich_codesign.py) |

### Coordinate generation and refinement

| Experiment | Question | Method, finding and next question | Code and evidence |
|---|---|---|---|
| E007 | Can a model predict coordinates directly? | A coordinate denoiser learned to correct noisy structures while persistent local errors limited sampling. A decoder with fixed bond lengths offered a direct test of the spacing problem. | [Coordinate U-Net](../src/protein_distance_diffusion/models/equivariant_pair_coordinate_unet.py), later control `e007_matched_fullscale_v1` |
| E008 | Does fixing adjacent spacing solve reconstruction? | A decoder rebuilt chains from angles at fixed spacing. Even the small training example missed its accuracy target. E009 tested a softer way to express local preferences. | [Kinematic decoder](../src/protein_distance_diffusion/models/e008_kinematic_decoder.py) |
| E009 | Can learned geometry distributions guide refinement? | A graph model combined coordinate corrections with preferences for lengths and angles. The coordinate-only control gave lower aligned error in the small diagnostic. The balance between local and global errors remained open. | [Bayesian refiner](../src/protein_distance_diffusion/models/e009_bayesian_refiner.py) |
| E010 | Can refinement improve local and global fit together? | A global refiner improved alignment while local distances worsened. A short controlled study adding local losses improved both averages. Later work tested whether the necessary corrections could be inferred from the available inputs. | [Refiner](../src/protein_distance_diffusion/models/e010_global_equivariant.py), [frozen auxiliary](e010_local_geometry_auxiliary.md), [observability](e010_student_direction_observability_v1.md) · `e010-phase4c-local-auxiliary`. Hybrid refinement studies on `e010-phase4d-hybrid-local-global`. |

### Parallel studies of sequence context and structural scale

| Experiment | Question | Method, finding and next question | Code and evidence |
|---|---|---|---|
| E011 | Does residue order help recover a hidden amino acid? | A masked Transformer used context on both sides. The pilot could not separate the benefit of order from amino-acid composition. Next-residue prediction removed access to future residues. | [Protocol](e011_sequence_context_only.md), [pilot result](https://github.com/simostocco/proteinGen/blob/30b657be81cd7bd943918980812d68ecaa0778de/reports/experiments/E011_sequence_context_only/pilot_v1/FINAL_REPORT.md), [masked model](../src/protein_sequence_generation/context.py) · `e011-sequence-context-only`. |
| E012 | What does a preceding sequence add beyond short contexts? | A causal Transformer was compared with count models. Further training raised loss on both panels. A separate warm start scored better. These controls helped frame the sequence-only comparisons in E016. | [Transformer](../src/protein_sequence_generation/model.py), [runner](../scripts/run_e012_causal_rope.py), [protocol](e012_causal_rope_sequence.md), [audit](e012_generalization_audit.md) · `e012-causal-rope-sequence`. |
| E013 | How much structure can a model learn without sequence? | A coordinate denoiser combined scalar and directional features. Local distance errors increased in a fixed-budget comparison, leaving model capacity and training duration as possible explanations. | [Denoiser](../src/protein_distance_diffusion/models/e013_unconditional_equivariant_denoiser.py), [report](e013_unconditional_equivariant_denoiser.md) · `e013_unconditional_se3_coordinate_generator_v1`. |
| E014 | Would a larger denoiser and more training resolve the errors? | Reconstruction improved over initialization at low and moderate noise. High-noise geometry remained weak. E015 examined how information moved between local neighborhoods and the whole chain. | [Capacity model](https://github.com/simostocco/proteinGen/blob/053ec32dd256349a6ff8504a0f796167f5c1c727/src/protein_distance_diffusion/models/e014_capacity.py), later matched E007 branch. |
| E015 | Can the model track shape and handedness at different scales? | A multiscale denoiser distinguished mirror-sensitive features and reused earlier estimates. Local geometry improved more consistently than overall folds. E016 addressed a complementary question about the next step in a growing chain. | [Parity model](../src/protein_distance_diffusion/models/e015_multiscale_parity_denoiser.py), [evaluation](e015_latest_evaluation_20261012.md) · `e015_integrated_multiscale_parity_selfconditioned_v1`. Includes losses, moving averages, gradient projection and self-conditioning. |

### Joint prediction and exploratory control

| Experiment | Question | Method, finding and next question | Code and evidence |
|---|---|---|---|
| E016 | How do sequence and structure inform each other? | Two sequence controls and two joint Transformers compared training coverage, measured geometry and chemistry. The joint models assigned higher probability to observed residues on the shared panel. Better prediction did not ensure successful generation, motivating explicit control of generated geometry. | [Scaled source and contracts](architecture.md#e016-scaled-comparison), [J1 continuation report](results/e016_global_pretraining.md) · [models and geometry](../src/protein_joint_sac/) and [training and evaluation snapshots](../research/e016/). |
| E017 | Can reinforcement learning steer generation toward geometric goals? | The R3 policy ran for 5,000 updates and 80,000 attempts. Its initial evaluation failed and the corrected comparison did not establish reliable control. Subsequent studies separated filtering from policy learning. | [R3 source](https://github.com/simostocco/proteinGen/tree/91576ff071bd42a07f4306bc315b496d22d5a3bf) · [V9.5](results/e017_v95_validation.md), [V9.6](results/e017_v96_recommendation.md). |

## Interpreting E017

The planned reinforcement learning study extended beyond the available project timeframe. The completed evaluations distinguish selecting favorable samples from improving the underlying model.

The [expanded V9.5 validation](results/e017_v95_validation.md) used 768 identities and 1,536 primary goals. After filtering, the percentage of goals met in one attempt (K1) increased by 1.758 percentage points (95% interval 0.260–3.190). The corresponding raw comparison did not establish an improvement. Reusing validation identities limits independent confirmation. A success rate per completed chain excludes aborted attempts, while a rate per attempt includes them.

In V9.6, arm A stopped after 500 updates and 8,000 attempts. Arm B stopped after 250 updates and 4,000 attempts. One seed per arm and unequal budgets do not establish whether the goal token or additional training explained the difference. Later records leave prior TEST access unresolved.

V9.7 tested the [training infrastructure](results/e017_v97_engineering.md) and evaluated [4,096 initialization candidates](results/e017_v97_admission.md) before production training. [Later external records](results_and_evidence.md) confirm arm A training only. No complete paired result was verified.

For the [recorded results](results_and_evidence.md), check the population and evaluation protocol before comparing studies. The [branch inventory](publication/branches.md), [source records](publication/integration_sources.json) and [E016 file hashes](publication/e016_sources.json) identify the original revisions.
