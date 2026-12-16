import math

import pytest
import torch

from protein_sequence_generation.baselines import evaluate
from protein_sequence_generation.common_support import score_positions
from protein_sequence_generation.vocabulary import ProteinVocabulary


def test_hand_counted_baselines(tmp_path):
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    train.write_text("id,sequence\nx," + "A" * 20 + "\n")
    test.write_text("id,sequence\ny," + "C" * 20 + "\nz," + "D" * 80 + "\n")
    result = evaluate(train, test)
    assert result["tokens"] == 100
    first, second = result["identities"]
    assert first["metrics"]["global_unigram"]["perplexity"] == pytest.approx(40)
    assert second["metrics"]["bucket_unigram"]["perplexity"] == pytest.approx(20)
    # Only the initial BOS history appears in training for these held-out strings.
    for name in ("bigram", "trigram"):
        assert first["metrics"][name]["ce"] == pytest.approx((math.log(21) + 19 * math.log(20)) / 20)
    bucket = result["summary"]["bucket_unigram"]
    assert bucket["equal_protein"]["ce"] == pytest.approx((math.log(40) + math.log(20)) / 2)
    assert bucket["pooled_token"]["ce"] == pytest.approx((math.log(40) + 4 * math.log(20)) / 5)


@pytest.mark.parametrize("line", ["", "b,AA", "b," + "X" * 20, "a," + "C" * 20, "b," + "A" * 20])
def test_bad_or_overlapping_input(tmp_path, line):
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    train.write_text("id,sequence\na," + "A" * 20 + "\n")
    test.write_text("id,sequence\n" + line + "\n")
    with pytest.raises(ValueError):
        evaluate(train, test)


def test_support_mass_and_noncanonical_targets():
    vocab = ProteinVocabulary(tokens=ProteinVocabulary().tokens[::-1])
    logits = torch.full((2, 24), 1e5)
    targets = torch.tensor(vocab.canonical_ids[:2])
    full, restricted, log_mass = score_positions(logits, targets, vocab)
    assert full.tolist() == pytest.approx([math.log(24)] * 2)
    assert restricted.tolist() == pytest.approx([math.log(20)] * 2)
    torch.testing.assert_close(full - restricted, -log_mass)
    with pytest.raises(ValueError):
        score_positions(logits, torch.tensor([vocab.pad_id, vocab.bos_id]), vocab)
    logits[0, 0] = torch.inf
    with pytest.raises(ValueError):
        score_positions(logits, targets, vocab)


def test_nonuniform_canonical_mass():
    vocab = ProteinVocabulary()
    logits = 100000 + torch.arange(24, dtype=torch.float64).reshape(1, -1)
    target = torch.tensor([vocab.canonical_ids[3]])
    full, restricted, log_mass = score_positions(logits, target, vocab)
    probabilities = logits.softmax(-1)
    mass = probabilities[:, vocab.canonical_ids].sum(-1)
    torch.testing.assert_close(log_mass, mass.log())
    torch.testing.assert_close(full, -probabilities[:, target.item()].log())
    torch.testing.assert_close(restricted, -(probabilities[:, target.item()] / mass).log())


@pytest.mark.parametrize(
    "logits, targets, message",
    [
        (torch.zeros(2, 24), torch.tensor([4]), "one target"),
        (torch.zeros(1, 24), torch.tensor([[4]]), "one target"),
        (torch.zeros(24), torch.tensor([4]), "vocabulary"),
        (torch.zeros(1, 23), torch.tensor([4]), "vocabulary"),
        (torch.zeros(1, 25), torch.tensor([4]), "vocabulary"),
        (torch.zeros(1, 24, dtype=torch.int64), torch.tensor([4]), "floating"),
        (torch.zeros(1, 24), torch.tensor([4.0]), "int64"),
        (torch.zeros(1, 24), torch.empty(1, dtype=torch.int64, device="meta"), "same device"),
    ],
)
def test_score_positions_rejects_invalid_inputs(logits, targets, message):
    with pytest.raises(ValueError, match=message):
        score_positions(logits, targets, ProteinVocabulary())


def test_canonical_scores_survive_dominant_special_token():
    vocab = ProteinVocabulary()
    logits = torch.zeros(2, 24, dtype=torch.float64)
    logits[:, vocab.bos_id] = 1e18
    logits[1, vocab.canonical_ids[0]] = math.log(19)
    targets = torch.tensor([vocab.canonical_ids[0]] * 2)
    full, restricted, log_mass = score_positions(logits, targets, vocab)
    assert restricted.tolist() == pytest.approx([math.log(20), math.log(2)])
    assert torch.isfinite(full).all() and torch.isfinite(log_mass).all()
    torch.testing.assert_close(full - restricted, -log_mass)
