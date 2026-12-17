# Published history and single-release plan

## Verified baseline

The integration starts at `6e63bf238a37c5153aad169443042d44aa44309c`. The [November inventory](branches.md) is a historical record. The snapshot below covers all 63 published heads at the integration baseline. Five names are ancestors of or equal to `main`. The 62 distinct tips reach 374 commits. The seven independent tips marked below reach **exactly the same commit set**. This follows from comparing the two `git rev-list` sets after `git merge-base --independent`. Reachability alone cannot recover the branch names.

A private bare repository fetched the 63 explicit head refs and the sole annotated tag, excluding internal refs, local-only work and working directories. A standalone bundle and exact ref manifest were hashed. A second empty bare repository restored from this bundle without alternates. Both passed strict full object checks, ref comparison and tag peeling. The copies share a host and are insufficient disaster protection. Maintain separate private preservation of local-only research and authorized asset inventories.

| Object | Fingerprint |
|---|---|
| Original unsigned annotated `v1.0.0` object | `5da781015a4f94d6fc9ad7246e89fdcf3198a42a` |
| Peeled commit | `6e63bf238a37c5153aad169443042d44aa44309c` |
| Private bundle SHA-256 | `ad017678a60e024768e3363582010c7fca3b0a17cc48097681e129c6b259a986` |
| Private ref manifest SHA-256 | `b918d7a60942375789348e9e6bcde933efa16870bf7654d68b965b254e2f2bcf` |

## Proposed gates before retiring any branches

1. Keep `main` as the only development branch. After a normal reviewed integration, freeze changes, enumerate heads and release references again, and repeat the allowlisted backup. Recompute the independent tips. Retain the original bundle permanently. Sign the manifest and verify a separately controlled, encrypted, retention-locked off-host copy by restoring it with no network or object alternates. Compare every ref, the annotated object, peeled commit, reachable objects and checksums. Restore missing names from this manifest only after approval.
2. In an isolated private mirror, construct **one** manifest-only archival commit with the independent tips as parents. Protect the single archive ref against deletion and updates. Compare its ancestry excluding the new commit to the pre-cleanup set. This leaves every original tree and commit intact and keeps the archive out of `main`. A protected ref is mutable by administrators. The locked backup provides independent retention.
3. For only one visible branch in the project, prefer a separate read-only archive repository after rights, privacy and object review. Test all pinned paths at identical commit IDs there, including raw file access. Migrate historical links by reviewed changes **before** retiring any names. Confirm access as an intended collaborator and retain required original URLs. If original URLs must survive in place, keep a protected, non-development archive branch in this repository with explicit approval. A private backup alone cannot keep public permalinks alive. If either access or redistribution is unresolved, retain the current heads.
4. Check PRs, forks, workflows, source pins, branch consumers and worktree associations. Verify all links and authorizations again and require explicit per-ref retirement approval. Stop on any drift. No branch retirement, archive publication or history edits are part of this integration.

## Sole public tag and Release

At baseline GitHub listed one version tag and no Release. A text scan of all 62 distinct tip trees found no references to `v1.0.0` or the abbreviated original tag and target IDs. No matching deployment, tag workflow run, issue reference or visible fork was found. New handoff documentation intentionally records the old identifiers. Search cannot rule out external citations, local tags, private consumers, caches or prior downloads.

1. Complete PR review, merge normally, verify the new main tree and require fresh portable and hosted checks on its exact SHA. Recheck release immutability, rulesets, signatures, Actions, deployment and package pins, source archives, submodules, downstream owners and citations. Request consumers pin the old SHA where needed. Moving a public tag changes source URLs and checksums. Existing clones may retain the old mapping.
2. Confirm the original annotated object and original commit are recoverable from the independent private archive. Record both old and proposed objects, the verified final SHA and consumer impact. Obtain explicit approval specific to replacing the tag. Stop if protections, immutable releases or unresolved dependencies prevent a safe change.
3. Only with separate authorization for a guarded tag replacement, prepare a new annotation named `v1.0.0` on that final commit in the isolated mirror. Require an atomic expected-old-object check on that tag alone. Never delete it first, bypass protections, push unrelated refs or create another public tag. If an approved guarded update is unavailable, leave the original intact.
4. Verify the remote annotation, peeled commit and downloaded source contents from an independent clean checkout. Before any immutable publication, a failed check requires pausing and requesting approval to restore the exact original object with the same guard. After verification and publication approval, use the sole `v1.0.0` tag for one current, non-prerelease GitHub Release. Disclose the old and new SHAs and checksum change. Attach no private artifacts, weights or datasets.

## Baseline branch manifest

The count is `git rev-list --count main..tip` at the baseline. It measures commits absent from main, including shared ancestry between historical lines. Do not sum the counts.

| Published branch | Full commit | Outside main | Independent tip |
|---|---|---:|---|
| `audit-baseline-20261002` | `058ac3e747d9dc28d1a3e9d0f449627de24cf2be` | 0 |  |
| `e007_matched_fullscale_v1` | `f717a98dfba48aa9fe574bdc9952c6442a52dd1e` | 32 | yes |
| `e007_vs_e014_readonly_comparison_v1` | `7e0ab0804deb06b8344d51659a7acb079dee3123` | 30 |  |
| `e010-condition-weight-counterfactual` | `058ac3e747d9dc28d1a3e9d0f449627de24cf2be` | 0 |  |
| `e010-phase4c-local-auxiliary` | `bc5ae4fe83a710f8b89401fa1d2b2d586f193d6e` | 10 |  |
| `e010-phase4d-hybrid-local-global` | `bfc840a9bd7e421c7e508cf41b3d66fdb31a6aa2` | 31 | yes |
| `e011-sequence-context-only` | `30b657be81cd7bd943918980812d68ecaa0778de` | 3 |  |
| `e012-causal-rope-sequence` | `52fa7dcf8bc0546c3ef6a91e60bccc0c76e41180` | 48 | yes |
| `e013_unconditional_se3_coordinate_generator_v1` | `dd421bde2a6b3a9b5eb549f72b874ae2ca875bac` | 14 |  |
| `e014_unconditional_coordinate_v_scaleup_v1` | `053ec32dd256349a6ff8504a0f796167f5c1c727` | 28 |  |
| `e015_integrated_multiscale_parity_selfconditioned_v1` | `0c49a5e93641c8e447e6b1d492ffbbeaaf7fecbf` | 53 | yes |
| `e016-dataset-governance-20261015-v1` | `9005f9de61399814765acffe88d06a73fd0100fb` | 22 |  |
| `e016-integrated-engineering-20261015-v1` | `9ff2fc573715bebf8598ff9b8e11ccbf194d61bc` | 23 |  |
| `e016-j1-aa-head-only-20261019-v1` | `de4bb261f4908ff682072d2f6db63d394cdf44b7` | 83 |  |
| `e016-j1-bidirectional-multitask-20261019-v1` | `7eb0e9d25e64a122ed4a75404cf31ad198adb7c6` | 85 |  |
| `e016-j1-clip-precision-pilot-20261018-v1` | `3e6cbe09d026b17e8e7695c8eed157726391a57d` | 74 |  |
| `e016-j1-full-sequence-20261018-v1` | `28d818d50184a7735b6822210d7021847e1372bd` | 81 |  |
| `e016-j1-global-pretraining-20261017-v1` | `f0a0e2d2f5a43a45d91c36612244b84a561be509` | 59 |  |
| `e016-j1-sequence-first-20261018-v1` | `51a18311660bb0c6a4e565a3d4e3c64bdfcb61d1` | 71 |  |
| `e016-j1-torsion-diagnostics-storage-20261018-v1` | `bbbc941be9635ac3acb647f8ec46a43e0ca56c6a` | 76 |  |
| `e016-j1-torsion-stabilization-20261018-v1` | `4cd6bd9f20803e44c1cb4afc4e3b3d02d182f5e1` | 78 |  |
| `e016-partial-supervision-20261016-v1` | `51b628ee2bc544125b41441285356db1fde02526` | 52 |  |
| `e016-r1b-afdb-msa-critic-20261019-v1` | `89e56c075d18d50370e058220acc84b908a1a48c` | 89 |  |
| `e016-r1c-reward-reliability-20261019-v1` | `5ba906ba67b6b59f90ed83c5dfaff1cff4742da9` | 93 |  |
| `e016-r1d-experimental-stability-20261020-v1` | `5bf80ec1636afb7f3639ca561a018d154c73fa8e` | 98 |  |
| `e016-r1e-generation-evaluation-20261020-v1` | `b3af952083099520e3fbebdda97130ad05f1b098` | 101 |  |
| `e016-real-pdb-pilots-20261016-v1` | `90ca5ad5fcb6f8501d6ce6ae19b0db51d742e219` | 29 |  |
| `e016-scaled10m-training-20261016-v1` | `b43807b76069893fda87fc630fd7f1f230ac18b1` | 38 |  |
| `e016-sequence-first-rl-readiness-20261019-v1` | `def9a0c7641a11b6da9675b1ebc39b3277a18610` | 87 |  |
| `e016-unused-train-census-20261018-v1` | `832a028340c90406cd6526a6324de6d7e8315737` | 79 |  |
| `e016-v3-cuda-n64-pdb-20261014-v1` | `5b26b8859c7cf9ec5999bcb1a06b2de29cc34100` | 16 |  |
| `e016-v3-foundations-20261014-v1` | `7acd3646c73c142b1ec4ea6b5fd40941e34872d2` | 12 |  |
| `e016-v3-gpu-unified-pdb-20261015-v1` | `5c09c4baf3ea506a7f202c24a9f9568dfe174e3e` | 21 |  |
| `e016-v3-readiness-20261014-v1` | `2081a569201dfd9bd2f45d60d8b4ac1d21c4a11c` | 14 |  |
| `e017-crisp-v2-20261021-v1` | `5ad0afccd93db379dcf469f910cc61f54ad4a8a1` | 104 |  |
| `e017-crisp-v3-20261021-v1` | `cc0915ef24b57e8c368e1b8bd43681ab8bbb98c4` | 108 |  |
| `e017-crisp-v3-dynamic-storage-20261021-v1` | `4374c4a766a088da4daf0b475a26357408876a8c` | 115 |  |
| `e017-crisp-v3-microbatch-20261021-v1` | `9c244462f3980ae8008e27fd957200e1354c62c3` | 117 |  |
| `e017-crisp-v3-throughput-20261021-v1` | `774371b3ea8724425c9fcc43702ad2233e70641e` | 118 |  |
| `e017-crisp-v3-training-admission-20261021-v1` | `b62978364dc054850f6b37e888baaa9d1638d4f6` | 116 |  |
| `e017-v4-multistep-20261022-v1` | `d8177be05f900960e89979d1e2867ba9945080a0` | 123 |  |
| `e017-v5-goal-observability-20261022-v1` | `f1bf4a58ebd3d32741887fb7a57e3745c7236678` | 124 |  |
| `e017-v51-safe-control-20261022-v1` | `732134d9aa2b3b30102d3a9e009b4665127f9506` | 125 |  |
| `e017-v6-frozen-candidates-20261023-v1` | `04ea6394381203f88dfc180972ccf512ee18f3e5` | 129 |  |
| `e017-v7-amortized-lowlevel-20261023-v1` | `e6ad343c10b5836415df18c4bf098ab5c38dfead` | 132 |  |
| `e017-v71-expected-return-20261023-v1` | `1f9a91b226460f163e13c501b9d2e1c524d84a42` | 133 |  |
| `e017-v72-counterfactual-ranking-20261023-v1` | `5e9c0f54e539c992220a8e2cdc292bf7aa5bce32` | 135 |  |
| `e017-v8-constrained-planning-20261023-v1` | `d3eb8b7d0ef361f7224c495abc1b71860b1f1bac` | 138 |  |
| `e017-v9-property-steering-20261023-v1` | `2ba4ccfc31b194323f7d1227da5a724bc260c72a` | 149 |  |
| `e017-v91-ordered-goal-recovery-20261023-v1` | `82d23e47d1d33a0a6b2d2ff542aef3e8d86d0bfe` | 165 |  |
| `e017-v92-prefix-feasibility-20261024-v1` | `95b27b0834fb36b0373bc89e7fdaec6773a85fb3` | 172 |  |
| `e017-v93-regional-controllability-20261024-v1` | `ea75b1d55f1883bf1635edd1f403f6334b15b895` | 182 |  |
| `e017-v94-production-recovery-20261025-v1` | `cec94486cb7ab53cd739a218b84e416e7ac9a7df` | 183 |  |
| `e017-v94r-packing-safety-20261025-v1` | `e390b87357c31a6cad8958ecd9292c942e01e57d` | 186 |  |
| `e017-v94r2-corrected-production-20261025-v1` | `afb72d824a8ab2bd9e438a47a4f1ae23cc615add` | 187 |  |
| `e017-v94r2-corrected-production-20261025-v2` | `44f1b69be638d492ee53e541f359d617a4320586` | 189 |  |
| `e017-v94r3-one-step-feasibility` | `5f13a45a205c6a328a37b5b2af6ec2df705f26b2` | 190 |  |
| `e017-v94r3-production-20261026` | `91576ff071bd42a07f4306bc315b496d22d5a3bf` | 194 | yes |
| `latest-work-snapshot-20261116` | `2030c692e6ebb90ddff05a91746f29978217ca65` | 11 | yes |
| `main` | `6e63bf238a37c5153aad169443042d44aa44309c` | 0 | yes |
| `pdb-supervised-split-20261016-v1` | `dbc43ebde00e2fb0a31ed1100d6ecb88ef6532c0` | 25 |  |
| `release/academic-v1` | `bc38d9b2a0597146c8b39da24c0297b6a36ca366` | 0 |  |
| `research-presentation-20261117` | `431e1d256f167df9ddeb43201f4b995b3e437d26` | 0 |  |
