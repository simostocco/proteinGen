# Scientific scope and limitations

## Predicting the next step and generating a chain

E016 measures how well a model predicts the next residue and local backbone geometry from an observed part of a protein. During free generation, the model must rely on its own earlier predictions. Small errors can accumulate and change which later steps are possible. Better predictions on measured structures therefore do not guarantee better generated chains.

The [comparisons](results_and_evidence.md) describe particular models and evaluation samples. Several runs used one training seed, and multiple prediction sites came from the same protein. Intervals across proteins do not measure variation across training runs. Related sequences across splits and reuse of evaluation data limit conclusions about [generalization to new protein families](datasets_and_splits.md).

## What the structure represents

A Cα trace places one point at the alpha carbon of each residue. It captures the path of the backbone but omits side chains and most atomic interactions. Pairwise distances alone also leave a structure indistinguishable from its mirror image. Geometric consistency, likelihood and simulated rewards cannot establish protein stability or function. Those claims require experimental biological validation.

## What can be reproduced

The offline examples use synthetic inputs or recorded scores. Recalculating the original E012 scores over a different vocabulary requires the original model outputs. Repeating a historical experiment requires its original data, split assignments, configuration, software environment and evaluation procedure. Trained inference also requires the matching checkpoint. The [reproducibility guide](reproducibility.md) identifies these requirements. The [handoff guide](handoff.md#pending-evidence-reconciliation) records the remaining checks against the final manuscript.
