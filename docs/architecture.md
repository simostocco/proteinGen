# Model architecture

## E016 scaled comparison

All four Transformers predict the next residue from the observed sequence prefix and target length. J1 and J2 also use the observed backbone. A second prediction conditioned on the next residue describes where its alpha carbon (Cα) lies.

```mermaid
flowchart LR
    P["Prefix sequence<br/>and target length"] --> S["S1 / S2<br/>Sequence Transformer"]
    P --> J["J1 / J2<br/>Geometry-aware Transformer"]
    G["Prefix Cα coordinates"] --> J
    C["Residue chemistry<br/>J2 only"] --> J
    S --> R["Next-residue probabilities"]
    J --> R
    J --> H["Geometry head"]
    A["Next residue<br/>observed or chosen"] --> H
    H --> O["Distance, bend and<br/>torsion distributions"]
```

### Four models, three comparisons

| Comparison | What changes | What stays fixed |
|---|---|---|
| S1 to S2 | S2 also trains on sequences without a complete Cα trace. | Both predict residues from sequence and length alone. Each has 12,085,588 trainable parameters. |
| S1 to J1 | J1 adds observed prefix geometry, pairwise attention bias and a geometry objective. | Both use the same eligible sequences and training positions. |
| J1 to J2 | J2 enables 22 chemical descriptors per residue. J1 sets chemistry-dependent inputs to zero. | Both use the same joint architecture with 12,351,746 trainable parameters. |

The S1–J1 comparison changes both the inputs and the training objective. It cannot isolate the effect of a single attention feature.

### From a prefix to a prediction

1. **Represent the observed chain.** A `BuildState` stores the requested length N (20–500), the first t canonical letters, a finite (t, 3) FP32 or FP64 coordinate array in ångströms and an aligned Boolean validity mask. It contains no future positions. The geometry convention is `ca_internal_signed_v1` with `NO_PLAN`. Sequence controls disable coordinates, coordinate validity and pair bias.
2. **Encode local and spatial context.** The encoder adds residue embeddings, projected features and a representation of target length and progress (N/500 and t/N). Local coordinate frames describe how neighboring bonds orient each residue. For J1 and J2, distances and relative frame orientations modify attention scores between observed residues, allowing distant sequence positions to interact through spatial proximity.
3. **Summarize the prefix.** The Transformer appends a learned query token. All visible positions can attend to each other because the input stops before the target. Rotary position embeddings (RoPE) encode sequence order. Eight residual blocks use pre-normalization, width 352, eight heads of width 44, fourfold feed-forward expansion with GELU and zero dropout. Batched attention masks padding.
4. **Predict the residue.** `actor.logits(state)` returns 20 unnormalized scores from the query representation. Applying softmax gives a probability distribution over the standard amino acids.
5. **Predict local geometry.** For J1 and J2, `actor.geometry_distribution(state, residue)` combines the query representation, a learned embedding of the chosen residue and its chemistry inputs. A 726 → 352 → 6 network with a SiLU activation predicts three locations and three log standard deviations. Evaluation supplies the observed next residue. A generated chain would instead depend on the model’s own choices.

### Training objective

The sequence loss is cross-entropy on the observed next residue. The joint models add mean negative log density over the available geometry components. Distance becomes defined after one residue, bend after two and signed torsion after three. The empty prefix contributes zero geometry loss.

The model fits Gaussian distributions in transformed coordinates. It uses log distance in ångströms, logit(bend/π) and atanh(torsion/π) for angles in radians. Log standard deviations are clipped to [−5, 2]. The density calculation includes the Jacobian of the transformation. The example prints parameters in this latent space, so its means cannot be interpreted directly as distances or angles.

All four models started from seed 42. AdamW used an effective batch of 64, peak learning rate 0.0003, 250 warmup updates followed by cosine decay, weight decay 0.01 and gradient clipping at 1.0. Training lasted 10,000 updates. The [evaluation design](results_and_evidence.md#e016-selection-versus-evaluation) explains checkpoint selection.

### Feature reference

The 38 input columns encode residue chemistry (22), bond length, bend, sine and cosine of torsion, crowding, three geometry masks, frame validity, a second copy of crowding, exposure, packing, three terminal flags and coordinate validity. Both crowding columns are part of the trained feature layout. Crowding sums `max(0, 1 − distance/8)²` over valid pairs separated by at least three positions. Exposure is 1/(1+crowding) at valid positions. Packing restricts crowding to carbon-only side chains. The pair bias uses eight radial bases over 0–20 Å, signed separation/500, local direction, relative frame rotation, chemical dot product/100 and three validity flags.

The `e016_prefix_chemistry_ca_v1` columns are side-chain C/N/O/S and heavy-atom counts, carboxyl, primary amine, guanidino, amide, imidazole, hydroxyl, indole, thiol, thioether, Gly, Pro, Cys, beta-branched, aromatic, chi count, cyclic constraint and carbon-only side chain. The [external register](publication/external_evidence.json) pins the registry and implementation. The [local lookup](../src/protein_joint_sac/chemistry/residues.py) derives all 22 values from residue properties. Its 20 rows and column order match the registered reference exactly. This removes dynamic loading and import-time environment changes. Full registry and admission checks remain prerequisites for historical replay.

### Implementation and source revisions

The [CPU factory](../src/protein_joint_sac/models/scaled.py) accepts `scaled_model(name)` with `name` set to `"J1"`, `"J2"`, `"S1"` or `"S2"`. It initializes weights on CPU and freezes the unused pair module for S1 and S2. Use `.eval()` and `torch.inference_mode()` for inspection. The model path needs only PyTorch and NumPy. [Training settings](../configs/e016_scaled10m/FROZEN.json) are the original four configurations. [Source hashes](publication/e016_sources.json) identify the original and distributed files.

| Local source | Role |
|---|---|
| [Joint actor](../src/protein_joint_sac/models/joint_actor.py) and [sequence control](../src/protein_joint_sac/models/sequence_only_actor.py) | Same prefix interface. Only the joint actor exposes a residue-conditioned geometry distribution. |
| [Encoder](../src/protein_joint_sac/models/dense_geometry_attention.py), [RoPE](../src/protein_joint_sac/models/rope.py), [frames](../src/protein_joint_sac/geometry/local_frames.py), [pair features](../src/protein_joint_sac/geometry/dense_pair_bias.py) | Encode the visible prefix and a query token. No future coordinate input. |
| [Batching and losses](../src/protein_joint_sac/models/batched_bc.py), [distribution](../src/protein_joint_sac/models/hybrid_distributions.py) | Compare literal and padded execution. Geometry loss is zero at the empty prefix. |
| [Loader and sampler](../src/protein_joint_sac/data/scaled_supervised.py), [metrics](../src/protein_joint_sac/evaluation/bc_metrics.py) | Read [population definitions](datasets_and_splits.md#e016-sequence-and-structure-data) and compute Cα proxies. |
| [Controller](../research/e016/scaled_bc.py.txt), [training](../research/e016/scaled_train.py.txt), [final evaluation](../research/e016/scaled_finalize.py.txt) | Read-only source snapshots. The original trainer takes `--name` and requires the original CUDA environment and data manifests. |

The [execution tree](https://github.com/simostocco/proteinGen/tree/d2651c898421f247f8163eed9e01e0f8a67d4788) at `d2651c898421f247f8163eed9e01e0f8a67d4788` contains the original implementation.

- Models and features — [S1 and S2](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/models/sequence_only_actor.py), [J1 and J2](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/models/joint_actor.py), [encoder](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/models/dense_geometry_attention.py), [pair bias](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/geometry/dense_pair_bias.py), [external chemistry adapter](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/chemistry/reference_adapter.py).
- Data and training — [supervised loader](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/data/scaled_supervised.py), [factory](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/scripts/e016_v3/scaled_bc.py), [batched loss](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/models/batched_bc.py), [trainer](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/scripts/e016_v3/scaled_train.py), [Checkpoint handling](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/src/protein_joint_sac/rl/checkpointing.py), [final evaluation](https://github.com/simostocco/proteinGen/blob/d2651c898421f247f8163eed9e01e0f8a67d4788/scripts/e016_v3/scaled_finalize.py).

The later [Markdown repair](https://github.com/simostocco/proteinGen/blob/b43807b76069893fda87fc630fd7f1f230ac18b1/scripts/e016_v3/scaled_finalize.py) affected report formatting only. It did not repeat TEST. The execution snapshots above retain the original evaluation logic with a portable placeholder for the controller’s machine path. The current loader takes an explicit data root and uses per-reader caches. The original training environment loaded chemistry definitions dynamically.

### Checkpoint boundary

The [CPU example](../examples/README.md#e016-forward-pass) runs with initialized weights by default. Its optional loader accepts only the [selected J1 and J2 checkpoints](publication/scaled_e016.json). Resuming training also requires the original optimizer, scheduler, sampler, counters, random states, data hashes and execution environment. The later J1 studies and E017 policies have distinct model histories. See the [validation record](publication/academic_validation.md), [scaled tests](../tests/test_e016_scaled.py), [interface tests](../tests/test_joint_contracts.py) and [geometry tests](../tests/test_public_joint_geometry.py).

## Supporting models

| Family | Input, objective and source | Release status |
|---|---|---|
| E000–E004 | Length and noisy pairwise distances → denoising with U-Net, axial and triangle variants. See [diffusion](../src/protein_distance_diffusion/diffusion/), [models](../src/protein_distance_diffusion/models/) and [training config](../configs/train_recovered_full_v.yaml). | Historical models. [Matrix assessment](../src/protein_distance_diffusion/evaluation/distance_matrix_quality.py) and its CSV CLI are supported. |
| E005–E010 | Sequence feedback, rich features, coordinate denoising, kinematic decoding, Bayesian and equivariant refinement test alternatives to fitting matrices alone. [Coordinate config](../configs/e007_coordinate_generator_v1.yaml), [decoder](e008_geometry_native_decoder.md), [prior](e009_bayesian_geometry_refiner.md), [Phase 4B](e010_phase4b_forensic_closeout.md). | Historical. E010's Cartesian and local losses can favor different updates. |
| E011 | Bidirectional masked-residue control. PAD/MASK then 20 residues, learned positions, 20 logits. [Code](../src/protein_sequence_generation/context.py), [settings](../configs/e011_sequence_context_only_v1.yaml). | Experimental. Masked context can include the right flank. |
| E012 | Causal RoPE Transformer, width 384, 8 layers, 6 heads, FFN 1536, 24 logits. [Pilot](../configs/e012_causal_rope_sequence_v1.yaml), [prefix and count controls](../src/protein_sequence_generation/e012.py). | [Count evaluation, score normalization and reaggregation](../examples/README.md) supported. Neural training historical. |
| E013–E015 | Unconditional equivariant coordinate denoising, scale control and typed multiscale features. Scalar, pseudoscalar, polar and axial channels distinguish reflection behavior. SO(3) chiral output and self-conditioning address information absent in distances. [Evaluation](e015_latest_evaluation_20261012.md). | Selected model components. Original runtime controllers on [experiment branches](publication/branches.md). |
| E016–E017 | Joint next-residue and internal-coordinate likelihood, then constrained policy experiments. [Contracts](../src/protein_joint_sac/contracts/__init__.py), [builder](../src/protein_joint_sac/geometry/ca_builder.py), [density](../src/protein_joint_sac/models/hybrid_distributions.py) and [soft targets](../src/protein_joint_sac/rl/soft_targets.py). | Initialized E016 CPU forward passes are supported. Trained states are conditional. Training, oracles and RL remain experimental. |

## E012 sequence prediction

The [Transformer](../src/protein_sequence_generation/model.py) consumes BOS followed by the first N−1 residues. Its [embeddings](../src/protein_sequence_generation/embeddings.py) supply rotary position information and requested length. All N residues are targets. The [pilot runner](../scripts/run_e012_causal_rope.py) uses the [pilot configuration](../configs/e012_causal_rope_sequence_v1.yaml). See the [original protocol](e012_causal_rope_sequence.md) for masking, length conditioning and the 2,000-update schedule. The [count and context utilities](../src/protein_sequence_generation/e012.py) provide separate controls. The 5,000 and 10,000-update [continuation records](../examples/historical_e012/sources.json) come from a later run.
