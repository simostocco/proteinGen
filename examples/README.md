# Offline CPU examples

[Install the package](../README.md#install-and-run) first. Run from the repository root or pass absolute paths from elsewhere. The forward example, baseline and matrix commands print JSON. Synthetic inputs carry no biological interpretation.

## E016 forward pass

```bash
python examples/e016/forward.py
```

The [example](e016/forward.py) builds the full J1 and J2 architectures with untrained weights. The scores illustrate the interface and have no biological interpretation. It prints two records labelled `initialized seed 42`. Each model sees four observed residues and their Cα coordinates with target length 20. `actor.logits(prefix)` returns 20 unnormalized scores in `ACDEFGHIKLMNPQRSTVWY` order. `actor.geometry_distribution(prefix, "F")` conditions on a fixed fifth residue. Its three means and log standard deviations are in latent space. The mask enables distance, bend and signed torsion at this prefix length. See [transforms and units](../docs/architecture.md#e016-scaled-comparison). No residues are sampled.

## Optional checkpoint inference

The repository does not include trained weights. If you already have an authorized copy of the selected J1 or J2 checkpoint, set `CHECKPOINT` to its file path and run the following from the checkout.

```bash
python examples/e016/forward.py --checkpoint "$CHECKPOINT"
```

The example checks the [selected SHA-256](../docs/publication/scaled_e016.json) before loading on CPU with `weights_only=True`. It requires the complete original 149,984,271-byte file, the [frozen configuration](../configs/e016_scaled10m/FROZEN.json), matching geometry version, update 10,000, chemistry buffer and strict state keys. It prints one `selected update 10000` record. Use a current patched PyTorch build. The checked environment used 2.16.0+cpu. The file includes training state, so allow additional memory. Never bypass these checks for third-party files. Weights remain external. This checks one conditional forward pass. It cannot reproduce the evaluation panel.

## Compare count models

```bash
proteingen-baselines examples/sequence/train.csv examples/sequence/evaluate.csv
```

Supply two UTF-8 CSVs with exactly the header `id,sequence`. IDs must be unique and nonempty within a file. Sequences are stripped, uppercased and checked against `ACDEFGHIKLMNPQRSTVWY`, 20–500 residues. Cross-file ID and exact sequence overlap are rejected. One row contributes one identity. Repeated strings with distinct IDs within a file have repeated weight. Ensure biological grouping independently.

[Evaluation](../src/protein_sequence_generation/baselines.py) calls [E012](../src/protein_sequence_generation/e012.py) on TRAIN alone. Add one to each of 20 residue counts per context. Use the pooled unigram, the length-specific unigram (20–64, 65–128, 129–256, 257–384, 385–500), previous residue or two previous residues. The model uses a beginning-of-sequence token at the left boundary, twice for the trigram. It does not predict an end-of-sequence token. An unseen context is uniform.

- `identities` contains per-row length, cross-entropy (CE), the mean negative log probability in nats per residue and perplexity (exp CE) for each baseline.
- `summary` gives the mean of per-row CEs (`equal_protein`) and their length-weighted mean (`pooled_token`). Exponentiate after aggregation. The fixture has 2 evaluation rows, 100 tokens. The bigram CEs are approximately 2.592967 and 2.470038 respectively.

## Score model outputs

The [canonical-support scorer](../src/protein_sequence_generation/common_support.py) compares the probability of the observed residue under two vocabularies. One includes special tokens, and the other contains only the 20 standard amino acids. Pass aligned finite floating logits of shape [positions, vocabulary size] and canonical int64 targets [positions] on the same device. Exclude padding before scoring. The E012 vocabulary orders PAD, BOS, EOS, UNK then the 20 residues. The function looks up canonical IDs from the vocabulary.

```python
import torch
from protein_sequence_generation import ProteinVocabulary
from protein_sequence_generation.common_support import score_positions

vocab = ProteinVocabulary()
logits = torch.zeros(1, len(vocab.tokens))
target = torch.tensor([vocab.canonical_ids[0]])
full, canonical, log_mass = score_positions(logits, target, vocab)
torch.testing.assert_close(full - canonical, -log_mass)
```

Full CE uses all logits. Canonical CE renormalizes over residue outputs and equals full CE plus log canonical mass. Compare on a declared common support. A historical full CE alone cannot recover that mass.

## Reaggregate historical E012 records

```bash
python examples/historical_e012/reaggregate.py
```

This standalone Python script needs only the standard library. It requires the complete four-panel manifest and checks the score hashes, columns and row counts before reporting results. The [source manifest](historical_e012/sources.json) pins four original JSON arrays at `52fa7dcf` and the derived CSV hashes. The CSVs retain only length, original full-output mean CE (`normal`), loss sum and bigram CE in original row order. No identifiers, sequences or predictions are needed. Recompute pooled CE as sum of loss sums divided by total residues, preserving original rounding. See the [expected results](../docs/results_and_evidence.md). This is arithmetic on recorded scores, with no neural forward pass or retrospective relabeling.

## Diagnose one Cα distance matrix

```bash
proteingen-geometry examples/geometry/valid.csv
proteingen-geometry examples/geometry/invalid.csv
```

Input is a finite nonempty square, headerless numeric CSV in Å, residue order on both axes, with no padding. A geometrically inconsistent matrix is valid diagnostic input. Inspect symmetry, diagonal and negative-distance counts before interpreting the upper-triangle and adjacent-distance summaries. Adjacent errors use 3.8 Å with a ±0.5 Å band.

The Gram test averages each pair with its transpose, clears the diagonal and uses squared distances. An asymmetric input or a negative distance can therefore pass this individual test. Inspect `symmetry_error_max_angstrom`, `diagonal_error_max_angstrom` and `negative_distance_count` first. The negative count uses the upper triangle.

The square fixture reports zero triangle violations and a valid Euclidean Gram matrix. The 1,1,3 triangle reports one violation and fails the Gram test. Both commands succeed. Check the rank-three reconstruction residual separately because Euclidean feasibility alone allows higher dimensions. Neither check guarantees chirality or physical plausibility.

The [assessor](../src/protein_distance_diffusion/evaluation/distance_matrix_quality.py) uses exact triangles through N=64 and seeded sampling above, full eigendecomposition through N=512 and a seeded submatrix above. Check `triangle_calculation` and `edm_calculation`. Memory grows quadratically. For explicitly masked complete submatrices use the Python function `assess_distance_matrix`.
