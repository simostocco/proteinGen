# ProteinGen

ProteinGen investigates how protein sequence and three-dimensional structure inform each other. Its central experiment, **E016**, asks whether a Transformer can predict the next amino acid more accurately when it sees the shape of the backbone so far. It also tests how well the model predicts the next step along that backbone.

The project brings together joint and sequence-only models, tools for evaluating sequence probabilities and backbone geometry, and the [research record from E000 to E017](docs/research_progression.md).

[Run the CPU example](#install-and-run) · [Explore the architecture](docs/architecture.md#e016-scaled-comparison) · [Read the results](#selected-experimental-results)

## E016 Joint Sequence–Structure Modeling

Residues far apart in a sequence can be neighbors in space. E016 tests whether a model can use those spatial relationships alongside the order of the amino acids.

At each step, the model sees the residues already observed (the *prefix*) and the target sequence length. The joint models also see the positions of the prefix’s alpha-carbon atoms (Cα). They make two predictions.

1. **Which residue comes next?** The model assigns a score to each of the 20 standard amino acids.
2. **Where does its Cα lie?** Given a residue choice, the model predicts a distribution over the next distance, bend angle and signed torsion. Each quantity becomes available once the prefix has enough atoms to define it.

During evaluation, the joint models receive measured prefix coordinates and the correct next residue for the geometry calculation. In free generation, a model must build on its own earlier choices. This distinction matters because errors can accumulate even when individual predictions are accurate.

## Architecture

All four models use an eight-layer Transformer with eight attention heads and a hidden width of 352. The joint models use distances and relative orientations to adjust how strongly each position attends to the others.

| Model | Input beyond sequence and length | What the comparison tests |
|---|---|---|
| **S1** | None | Sequence-only baseline trained on proteins eligible for the joint study |
| **S2** | None | Effect of training on a broader set of sequences |
| **J1** | Observed Cα coordinates | Contribution of prefix geometry relative to S1 |
| **J2** | Observed Cα coordinates and residue chemistry descriptors | Contribution of explicit chemistry features relative to J1 |

The [model factory](src/protein_joint_sac/models/scaled.py) builds all four variants. The [architecture guide](docs/architecture.md#e016-scaled-comparison) explains the features and training objectives. The [original configurations](configs/e016_scaled10m/FROZEN.json) list the settings for each model.

## Available components

| Component | How to start | Additional assets |
|---|---|---|
| **E016 CPU demonstration** | [Run J1 and J2](examples/README.md#e016-forward-pass) on four synthetic residues and inspect both outputs | None. The weights are initialized and untrained. |
| **E016 trained inference** | [Load a selected checkpoint](examples/README.md#optional-checkpoint-inference) to evaluate the same prefix | An authorized local copy of a selected J1 or J2 checkpoint. Weights are not included. |
| **Sequence evaluation** | [Compare four statistical baselines](examples/README.md#compare-count-models) or [score model outputs](examples/README.md#score-model-outputs) over a common amino-acid vocabulary | Example CSVs included. Neural scoring requires logits and targets. |
| **E012 score analysis** | [Recalculate aggregate metrics](examples/README.md#reaggregate-historical-e012-records) from recorded per-protein scores | Included tables and the Python standard library |
| **Cα geometry diagnostics** | [Check a distance matrix](examples/README.md#diagnose-one-cα-distance-matrix) for symmetry, local distances, triangle violations and Euclidean consistency | Example matrices included |
| **Historical experiments** | [Find implementations and reports](docs/research_progression.md#experiment-index) by experiment number | Repeating a run may require its original datasets, weights, hardware and software environment |

## Install and run

Use Python 3.11 or newer. From the repository root on Linux, create a virtual environment and install the CPU build of PyTorch and the project.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -m pip check
```

Run the joint models offline.

```bash
python examples/e016/forward.py
```

Expect two JSON records labeled `initialized seed 42`, one for J1 and one for J2. Each contains 20 residue scores, geometry distribution parameters and a mask indicating which quantities are defined. **These numbers demonstrate the model interface. They have no trained predictive meaning.**

Try the other tools with the included examples.

```bash
proteingen-baselines examples/sequence/train.csv examples/sequence/evaluate.csv
proteingen-geometry examples/geometry/valid.csv
proteingen-geometry examples/geometry/invalid.csv
python examples/historical_e012/reaggregate.py
```

The invalid matrix deliberately violates a triangle inequality. The [examples guide](examples/README.md) explains the input formats and expected diagnostics.

## Research progression

| Experiments | Research question and approach |
|---|---|
| E000–E004 | Can diffusion produce consistent Cα distance matrices? These studies tested symmetry, local distances and geometric constraints. |
| E005–E010 | Can sequence information and direct coordinate modeling improve backbone geometry? Controlled refinements compared local accuracy with global alignment. |
| E011–E012 | How much does sequence context contribute? Masked prediction used surrounding residues, while causal prediction used only preceding residues and was compared with count models. |
| E013–E015 | Can models that respect rotations and translations recover structure at several scales? These experiments examined local backbone quality, handedness and overall shape. |
| **E016** | Can one model learn both residue probabilities and local structure? The four-model comparison separates sequence coverage, observed geometry and chemistry features. |
| E017 | Can reinforcement learning steer generated geometry toward specified goals? Evaluations distinguished the quality of raw samples from the yield after filtering. |

## Selected experimental results

The E016 comparison used a common test panel of **320 protein identities and 1,280 prefixes**. The table shows amino-acid negative log likelihood at the checkpoint selected for each model. Lower values indicate more probability assigned to the observed next residue.

| Model | Selected training update | Test loss (nats per residue) |
|---|---:|---:|
| S1 | 7,500 | 2.871509 |
| S2 | 10,000 | 2.862293 |
| J1 | 10,000 | 2.832710 |
| J2 | 10,000 | 2.834547 |

Both joint models had lower residue loss than the sequence controls on this panel. J2 had lower mean geometry loss than J1 and slightly higher residue loss. Each model used one training seed. S2 used a broader training population and a separate validation panel for checkpoint selection. See the [evaluation protocol and full measurements](docs/results_and_evidence.md#e016-selection-versus-evaluation).

The [J1 follow-up](docs/results/e016_global_pretraining.md) illustrates the distinction between prediction and generation. Further training improved validation perplexity from 15.865763 to 15.733081, but the resulting model failed the free-generation evaluation.

Other experiments found similar limits to what a single metric can show. [E010](docs/results_and_evidence.md#representation-and-sequence-controls) improved local accuracy more than global alignment. E012 prediction loss rose on both evaluation panels between 5,000 and 10,000 updates. [E017](docs/results_and_evidence.md#e017-constrained-geometry) increased filtered yield in some settings without establishing reliable control over the requested geometry.

## Documentation and reproducibility

- The [dataset guide](docs/datasets_and_splits.md) describes sequence identity, structural observations and checks for related proteins across splits.
- The [evidence register](docs/results_and_evidence.md) connects measurements to source revisions, evaluation populations and unsuccessful experiments.
- The [reproducibility guide](docs/reproducibility.md) distinguishes offline software checks, recalculation from recorded scores and experiments requiring external assets.
- The [CPU validation report](docs/publication/academic_validation.md) describes the tests and checkpoint comparisons. To run the portable suite, install development dependencies with `python -m pip install '.[dev]'` and run `bash scripts/check_portable.sh`.

## Scientific scope and limitations

Related sequences across splits, repeated use of evaluation data and single-seed comparisons limit claims about generalization to new protein families. Cα coordinates describe a backbone trace and omit atom-level interactions. [Scientific limitations](docs/limitations.md) discusses these constraints in detail.

**Computational evaluation does not establish experimentally validated protein function or stability.**

## License and references

Original code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for source attribution and separate terms. External datasets and model weights are excluded.

For work building on ProteinGen, cite the experiment identifier, the [original implementation revision](docs/architecture.md) and the [evaluation record](docs/results_and_evidence.md) for the comparison you use.
