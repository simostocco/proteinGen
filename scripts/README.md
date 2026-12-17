# Running ProteinGen

Run commands from the repository root after [installing the package](../README.md#install-and-run). The examples below use the CPU and included files.

## Start with E016

```bash
python examples/e016/forward.py
```

The [forward example](../examples/e016/forward.py) builds [J1 and J2](../src/protein_joint_sac/models/joint_actor.py) using the [four-model factory](../src/protein_joint_sac/models/scaled.py). It prints one JSON record per model with amino-acid scores and local geometry parameters. Both models start with untrained weights. Use this to check the interface. The [sequence-only models](../src/protein_joint_sac/models/sequence_only_actor.py) provide the S1 and S2 controls.

If you have an authorized copy of a selected J1 or J2 checkpoint, set `CHECKPOINT` to its path and run `python examples/e016/forward.py --checkpoint "$CHECKPOINT"`. The [loader](../examples/README.md#optional-checkpoint-inference) verifies the file before evaluating the synthetic prefix.

## Other offline tools

| Command | Output |
|---|---|
| `proteingen-baselines examples/sequence/train.csv examples/sequence/evaluate.csv` | [Four count models](../src/protein_sequence_generation/baselines.py) scored per protein and per residue |
| `proteingen-geometry examples/geometry/valid.csv` | [Matrix diagnostics](../src/protein_distance_diffusion/evaluation/geometry_cli.py) for symmetry, local distances, triangle inequalities and Euclidean geometry |
| `python examples/historical_e012/reaggregate.py` | [Aggregate E012 scores](../examples/historical_e012/reaggregate.py) from the supplied tables, using only the Python standard library |

See the [examples guide](../examples/README.md) for input formats and expected values. For automated checks, run `python -m pip install '.[dev]'` and then [`bash scripts/check_portable.sh`](check_portable.sh).

## Research workflows requiring external assets

These scripts can write results or start training. Check the [experiment index](../docs/research_progression.md) for the corresponding revision and configuration first.

| Task | Historical entry point | Prerequisites |
|---|---|---|
| Prepare E011 controls | [prepare_e011_sequence_context.py](prepare_e011_sequence_context.py) | Historical manifests, diagnostic reports and source checks |
| E012 pilot | [run_e012_causal_rope.py](run_e012_causal_rope.py) | Frozen panels, sequence caches, source and execution contract |
| Neural sequence evaluation | [evaluate_sequence_model.py](evaluate_sequence_model.py) | Compatible checkpoint and evaluation manifest |
| E016 historical joint comparison | [Original execution revision](../docs/architecture.md#e016-scaled-comparison) | Observation ownership, external chemistry registry and frozen state |

E011 searches the repository by default. To include other preserved E005/E006 report trees, set `PROTEINGEN_HISTORY_ROOTS` to their repository roots separated by the system path separator. Use the original revision to reproduce the recorded source checks.
