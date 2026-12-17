# Reproducibility and execution boundaries

## What can be reproduced?

| Goal | What you need | What the result means |
|---|---|---|
| Run the [CPU examples](../examples/README.md) | [Installed package](../README.md#install-and-run) and included fixtures | Checks the initialized E016 architecture, statistical baselines and geometry diagnostics. |
| Recalculate [E012 scores](../examples/README.md#reaggregate-historical-e012-records) | Standard library and four included score tables | Recovers aggregate metrics from recorded scores without rerunning the neural model. |
| Inspect [E016 training and evaluation](results_and_evidence.md#e016-selection-versus-evaluation) | [Selected checkpoints and panel identifiers](publication/scaled_e016.json), [configurations](../configs/e016_scaled10m/FROZEN.json) and [original code](architecture.md#e016-scaled-comparison) | Documents the measurements and selection rules. Independent verification of file hashes requires the original files. |
| Run [trained J1 or J2 inference](../examples/README.md#optional-checkpoint-inference) | One of the two verified external checkpoints | Tests the selected model on the example prefix. Repeating the test panel requires the original data and evaluator. |
| Repeat training or evaluation | Original datasets, software environment and hardware, plus model states where required | Experimental workflows with run-specific dependencies. |

## From a clean source clone

Follow the [installation instructions](../README.md#install-and-run) and run the [portable checks](publication/academic_validation.md). Synthetic CPU tests cover tokenization, causal masks, context controls, denoiser shape/padding, rotational/reflection behavior, parity types, self-conditioning, PCGrad, signed internal-coordinate round trips, action densities and terminal SAC targets. They do not train a research model or call external folding services.

The [E016 source ledger](publication/e016_sources.json) binds the model and loader to their execution revision. Earlier imports are listed with exact original commits in [integration_sources.json](publication/integration_sources.json). The E011 and E012 configurations document the settings used in the original experiments.

## To reproduce the research numbers

You need the exact external data release, accepted identity/observation manifests, split definitions, missing-residue masks, normalization statistics, checkpoint and optimizer lineage, evaluator revision and random seeds. Follow the experiment's original branch rather than mixing later model, loader and reward versions. The repository does not include these payloads or promise their availability. The baseline [usage guide](baseline_usage.md) explains historical preprocessing/training commands; those commands are not part of the verified clean-clone test procedure.

PDB observations, UniRef corpora, AlphaFold outputs and pretrained models have their own provenance and terms. A code license does not license those assets. No new dataset acquisition or redistribution is performed here. Later E016 practical split limitations and E017 validation reuse must remain part of interpretation; TEST independence has not been established.

## Historical environments

E014 and E015 training depends on the original data layout and recovery procedures. E016 training and E017 reinforcement learning also rely on external chemistry definitions, data checks and run-specific records. See the [experiment index](research_progression.md) for the corresponding implementations and the [branch inventory](publication/branches.md) for historical snapshots.

The [validation record](publication/academic_validation.md) distinguishes offline software tests from local checkpoint comparisons. The [earlier validation report](publication/validation.md) describes the November environment.
