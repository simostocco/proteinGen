# Validation and historical scripts

Run `bash scripts/check_portable.sh` after the [development install](../README.md#install-and-run) for the offline CPU checks used by CI. The remaining scripts are historical workflows.

For offline sequence evaluation, use `proteingen-baselines`. For Cα matrices use `proteingen-geometry`. The [examples](../examples/README.md) include a standalone reaggregation of recorded E012 scores.

The scripts in this directory belong to individual research runs.

| Task | Historical entry point | Prerequisites |
|---|---|---|
| Prepare E011 controls | [prepare_e011_sequence_context.py](prepare_e011_sequence_context.py) | Historical manifests, diagnostic reports and source checks |
| E012 pilot | [run_e012_causal_rope.py](run_e012_causal_rope.py) | Frozen panels, sequence caches, source and execution contract |
| Neural sequence evaluation | [evaluate_sequence_model.py](evaluate_sequence_model.py) | Compatible checkpoint and evaluation manifest |
| E016 CPU forward | [Installed example](../examples/README.md#e016-forward-pass) | Initialized offline or selected external state |
| E016 historical joint comparison | [Original execution revision](../docs/architecture.md#e016-scaled-comparison) | Observation ownership, external chemistry registry and frozen state |

E011 searches the repository by default. To include other preserved E005/E006 report trees, set `PROTEINGEN_HISTORY_ROOTS` to their repository roots separated by the system path separator. Use the original revision for sealed execution.

Use the [experiment index](../docs/research_progression.md) to identify the original revision before inspecting a workflow. Versioned scripts can enforce different dataset, checkpoint, filesystem and resume rules. Some launchers write outputs or start training. The [portable validation selection](../docs/publication/academic_validation.md) runs independently of them.
