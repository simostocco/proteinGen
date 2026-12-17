# Contributor handoff

1. Start with the [examples](../examples/README.md), [model registry](architecture.md), [research progression](research_progression.md) and [validation record](publication/academic_validation.md). Keep supported tools separate from historical launchers.
2. Locate an experiment through the [November inventory](publication/branches.md). Resolve the exact source SHA and configuration, then verify the [source ledger](publication/integration_sources.json) and [external fingerprints](publication/external_evidence.json). Branch names can move. A source snapshot preserves loose files and may lack the execution environment.
3. For any proposed result, record the command, source and configuration digests, split, unit, mask, normalization, seed, checkpoint selection rule, evaluator revision and denominator. Distinguish attempted and successful outputs. Keep historical files immutable. Add corrections as separate versioned evidence.
4. For changes to supported software, run the focused CPU suite and check an installed wheel from outside the checkout. Preserve historical metric definitions and include hand-calculated controls. Review new content and commit metadata for privacy, secrets, machine paths, asset rights and links before sharing.
5. The local methodology tip is `cac07729d5a30d3d8a7f99997a5a4feee9533939`. Its canonical scorer originated at `66b1560757a34073127719dd068c32750fefe755`. Only the scorer was imported. Other sprint analyses and noise changes remain separate. Restore only reviewed references in private storage. Never mirror internal refs, research data or model payloads into a release.

Review the [63-head preservation manifest and single-release gates](publication/branch_preservation.md) before proposing changes to any branch or tag. The [E016 import ledger](publication/e016_sources.json) maps integrated paths to the execution source.

## Original records and release copies

The pre-cleanup tree at `99a857d634997191ff7f7c93e726f655cdd31a30` preserves the original path spellings in the research and recovery documents. Release copies use relative locations or placeholders. For example, the E016 continuation report omits two machine-specific checkpoint prefixes. In the [ledger](publication/integration_sources.json), `source_sha256` identifies the original bytes and `sha256` checks the distributed copy where both fields appear. Never substitute a release copy for an exact historical source seal.

## Pending evidence reconciliation

Obtain the definitive `ProteinGen_Research_Report_v3.zip` and `ProteinGen_Final_Methodology_Sprint.zip` outside Git. Verify supplied checksums and inventory the manuscript, supplements, figure sources, numerical tables, corrections, scripts and execution references. Map each claim to the [register](results_and_evidence.md) and identify any unmatched values explicitly.

Priority checks include the E010 slope exception, E012 full versus canonical support and homology subsets, covariance conventions, E015 exposure and failed controls, E016 panel/selection differences and E017 repaired gates and missing paired outcomes. Confirm which methodology changes actually produced outputs. Preserve earlier values alongside corrected values and explain any changes. Require evidence review before scientific sign-off.
