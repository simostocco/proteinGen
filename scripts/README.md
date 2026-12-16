# Historical research scripts

For offline sequence evaluation, use `proteingen-baselines`. For Cα matrices use `proteingen-geometry`. The [examples](../examples/README.md) include a standalone reaggregation of recorded E012 scores.

The scripts in this directory belong to individual research runs.

| Task | Historical entry point | Prerequisites |
|---|---|---|
| Prepare E011 controls | [prepare_e011_sequence_context.py](prepare_e011_sequence_context.py) | Historical manifests, diagnostic reports and source checks |
| E012 pilot | [run_e012_causal_rope.py](run_e012_causal_rope.py) | Frozen panels, sequence caches, source and execution contract |
| Neural sequence evaluation | [evaluate_sequence_model.py](evaluate_sequence_model.py) | Compatible checkpoint and evaluation manifest |
| E016 joint comparison | [Original execution revision](../docs/architecture.md#e016-scaled-comparison) | Observation ownership, external chemistry registry and frozen state |

Use the [experiment index](../docs/research_progression.md) to identify the original revision before inspecting a workflow. Versioned scripts can enforce different dataset, checkpoint, filesystem and resume rules. Some launchers write outputs or start training. The [portable validation selection](../docs/publication/academic_validation.md) runs independently of them.
