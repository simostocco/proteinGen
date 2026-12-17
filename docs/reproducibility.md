# Reproducing ProteinGen results

## Start with the included examples

From a clean checkout, follow the [CPU installation instructions](../README.md#install-and-run). Run these commands from the repository root.

```bash
python examples/e016/forward.py
python examples/historical_e012/reaggregate.py
```

The first command exercises the full J1 and J2 architectures with initialized weights on a synthetic prefix. Expect two JSON records with 20 residue scores and three pairs of geometry parameters. These outputs verify the interface. They cannot establish prediction quality.

The second command recomputes E012 statistics from four tables of recorded per-protein scores. It checks row counts and file hashes before reporting results. This calculation uses the Python standard library. Comparing probabilities after excluding special tokens would require the original model logits.

## Check the implementation

```bash
python -m pip install '.[dev]'
bash scripts/check_portable.sh
```

The [portable suite](../scripts/check_portable.sh) checks dependencies, lint, documentation links and file hashes. It tests sequence scoring, geometry calculations, attention masks, padding, coordinate transformations and E016 losses. It also runs the installed commands outside the source directory. Use the script to reproduce the [CPU validation](publication/academic_validation.md). The full historical test collection has additional data and runtime requirements.

## Evaluate a trained checkpoint

The [optional example](../examples/README.md#optional-checkpoint-inference) accepts an authorized copy of either selected J1 or J2 checkpoint. Set `CHECKPOINT` to the original local file path.

```bash
python examples/e016/forward.py --checkpoint "$CHECKPOINT"
```

The loader checks the file hash against the [selection record](publication/scaled_e016.json) before loading on CPU. It verifies the configuration, geometry version, update number, chemistry buffer and model state. This runs the same synthetic example with trained weights. The full TEST comparison requires the evaluation panels and original structures.

## Reproduce an experiment

1. Locate the experiment in the [index](research_progression.md). Use its exact source revision and configuration. The [E016 manifest](publication/e016_sources.json) and [earlier source records](publication/integration_sources.json) distinguish original files from portable adaptations.
2. Check the [dataset definition](datasets_and_splits.md), sequence and observation assignments, masks, training statistics and [external file hashes](publication/external_evidence.json). Record missing prerequisites before attempting a run.
3. Match the evaluation code, random seeds, checkpoint selection rule, input features and aggregation unit. Compare the same population at the same training budget. For E016, distinguish the broader S2 panel from the shared panel. Report results against the [recorded measurements](results_and_evidence.md).

E014 and E015 depend on their original storage and recovery procedures. E016 training and E017 reinforcement learning require additional chemistry definitions, data checks and run-specific records. The [historical workflows](../scripts/README.md) and [baseline guide](baseline_usage.md) describe these environments. The [earlier validation report](publication/validation.md) documents a separate set of checks.

PDB observations, UniRef data, AlphaFold outputs and pretrained weights have separate terms. The source license grants no rights to those assets. Repeating an earlier evaluation cannot turn a previously used dataset into an independent test.
