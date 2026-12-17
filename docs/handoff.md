# Contributor guide

## First run

Start at the [README](../README.md#install-and-run). After installation, run `python examples/e016/forward.py` from the repository root. Read the [example](../examples/e016/forward.py) alongside the [architecture guide](architecture.md#e016-scaled-comparison). Follow the prefix through `scaled_model`, `logits` and `geometry_distribution`. The supplied example needs no research data.

## Where to make a change

| Task | Start here | Check your change |
|---|---|---|
| Inspect a joint or sequence-only model | [Model factory](../src/protein_joint_sac/models/scaled.py) and [prefix encoder](../src/protein_joint_sac/models/dense_geometry_attention.py) | [E016 tests](../tests/test_e016_scaled.py) compare individual prefixes with padded batches and check the geometry masks. |
| Study an additional input feature | [Residue descriptors](../src/protein_joint_sac/chemistry/residues.py) and [batch features](../src/protein_joint_sac/models/batched_bc.py) | Check both execution paths, preserve the original feature order and test that future residues cannot enter the prefix. |
| Compare sequence scores | [Count baselines](../src/protein_sequence_generation/baselines.py) and [probability normalization](../src/protein_sequence_generation/common_support.py) | Use [hand-counted examples](../tests/sequence/test_baselines.py). Specify the vocabulary and whether proteins or residues receive equal weight. |
| Interpret an earlier result | [Experiment index](research_progression.md) and [evidence register](results_and_evidence.md) | Match the original revision, configuration, evaluation population, checkpoint and metric definition. |

When using an AI agent, give it the experiment ID, source revision, target files and expected check. Specify which external assets are available. For a software change, run the focused test first, then [the portable suite](reproducibility.md#check-the-implementation). Report which commands ran, which assets were available and which conclusions the checks support. Historical launchers can start training or write results. Inspect their prerequisites before use.

## Preserving research evidence

Keep original measurements and reports intact. Record new analyses separately with the command, source revision, configuration, input hashes, split, random seed, selection rule and denominator. For generation, distinguish attempts, completed samples and filtered outcomes. Keep private machine paths, credentials, data and weights out of commits.

The [E016 file manifest](publication/e016_sources.json) and [source records](publication/integration_sources.json) use `source_sha256` for original bytes and `sha256` for the distributed file where both are present. For example, the E016 continuation report omits two machine-specific checkpoint prefixes. Revision `99a857d634997191ff7f7c93e726f655cdd31a30` retains the earlier path spellings. The [historical branch inventory](publication/branches.md) and [branch mapping](publication/branch_preservation.md) describe snapshots at their stated dates.

The canonical scorer originated at `66b1560757a34073127719dd068c32750fefe755` in the local methodology history ending at `cac07729d5a30d3d8a7f99997a5a4feee9533939`. Only the scorer was imported. Other analyses and noise changes belong to that separate history.

## Pending evidence reconciliation

The measurements in this repository come from experiment records. Comparison with the definitive manuscript and methodology outputs remains incomplete. The external sources are `ProteinGen_Research_Report_v3.zip` and `ProteinGen_Final_Methodology_Sprint.zip`. Verify their checksums before linking figures, tables or corrections to source revisions.

Check the E010 length trend, E012 output vocabularies and homology subsets, covariance conventions, E015 training exposure and evaluator controls, E016 panel selection and E017 corrected and incomplete comparisons. If a number differs, retain both values and explain the population, protocol or source difference where known.
