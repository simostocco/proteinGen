# Validation and historical scripts

Run `bash scripts/check_portable.sh` after the [development install](../README.md#install-and-run) for the offline CPU checks used by CI. For the [E016 forward pass](../examples/README.md#e016-forward-pass), run `python examples/e016/forward.py` from the repository root. It uses initialized weights unless you supply a verified checkpoint.

For offline sequence evaluation, use `proteingen-baselines`. For Cα matrices use `proteingen-geometry`. The [examples](../examples/README.md) include a standalone reaggregation of recorded E012 scores.

## Historical research workflows

| Task | Historical entry point | Prerequisites |
|---|---|---|
| Prepare E011 controls | [prepare_e011_sequence_context.py](prepare_e011_sequence_context.py) | Historical manifests, diagnostic reports and source checks |
| E012 pilot | [run_e012_causal_rope.py](run_e012_causal_rope.py) | Frozen panels, sequence caches, source and execution contract |
| Neural sequence evaluation | [evaluate_sequence_model.py](evaluate_sequence_model.py) | Compatible checkpoint and evaluation manifest |
| E016 historical joint comparison | [Original execution revision](../docs/architecture.md#e016-scaled-comparison) | Observation ownership, external chemistry registry and frozen state |

E011 searches the repository by default. To include other preserved E005/E006 report trees, set `PROTEINGEN_HISTORY_ROOTS` to their repository roots separated by the system path separator. Use the original revision to reproduce the recorded source checks.

Use the [experiment index](../docs/research_progression.md) to identify the original revision before inspecting a workflow. Versioned scripts can enforce different dataset, checkpoint, filesystem and resume rules. Some launchers write outputs or start training. The [portable validation selection](../docs/publication/academic_validation.md) runs independently of them.
