"""Scaled E016 regression checks with no research data or learned weights."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.e016.forward import load_selected
from protein_joint_sac.chemistry.residues import CHEM_NAMES, chemistry_table
from protein_joint_sac.contracts import AA, BuildState, GeneratedProtein
from protein_joint_sac.data.accepted_supervised import CoordinateReader
from protein_joint_sac.data.scaled_supervised import Data, canonical, internal
from protein_joint_sac.evaluation.bc_metrics import trace_metrics
from protein_joint_sac.models.batched_bc import collate, encode_batch, losses
from protein_joint_sac.models.scaled import scaled_model

ROOT = Path(__file__).resolve().parents[1]
XYZ = torch.tensor([[0, 0, 0], [3.8, 0, 0], [4, 3.8, 0], [3, 4, 3.6]], dtype=torch.float64)


def test_execution_fingerprints_and_chemistry():
    record = json.loads((ROOT / "docs/publication/e016_sources.json").read_text())
    assert (
        record["execution_commit"]
        == json.loads((ROOT / "docs/publication/scaled_e016.json").read_text())["execution_commit"]
    )
    for path, spec in record["files"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == spec["sha256"], path
    assert (
        hashlib.sha256(chemistry_table().astype("<f8").tobytes()).hexdigest()
        == record["chemistry_table_sha256_le_float64"]
    )
    assert hashlib.sha256(",".join(CHEM_NAMES).encode()).hexdigest() == record["chemistry_columns_sha256_csv"]


@pytest.mark.parametrize(
    "name,first", [("J1", -0.078857414), ("J2", -0.133289874), ("S1", -0.141544044), ("S2", -0.141544044)]
)
@torch.inference_mode()
def test_scaled_prefix_and_batched_objective(name, first):
    before = torch.random.get_rng_state()
    m = scaled_model(name).eval()
    assert torch.equal(before, torch.random.get_rng_state())
    joint = name.startswith("J")
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == (12351746 if joint else 12085588)
    assert m.encoder.config.chemistry == (name == "J2")
    states = [BuildState(tuple("ACDE"[:t]), XYZ[:t], 20) for t in range(5)]
    logits = torch.stack([m.logits(s) for s in states])
    assert logits.shape == (5, 20)
    # First logit from the seed-42 CPU execution source on this exact prefix.
    assert logits[-1, 0].item() == pytest.approx(first, abs=1e-5)
    b = collate(states, "cpu")
    torch.testing.assert_close(m.aa_head(encode_batch(m, b)), logits, atol=1e-5, rtol=1e-5)
    labels = torch.full((5,), AA.index("F"))
    g = torch.tensor([[3.8, 1.4, -0.5]] * 5, dtype=torch.float64)
    aa, geom, components = losses(m, b, labels, g if joint else None)
    torch.testing.assert_close(aa, -logits.log_softmax(-1)[:, AA.index("F")])
    if not joint:
        assert not geom.any() and not components.any()
        masked = BuildState(tuple("ACDE"), torch.zeros_like(XYZ), 20, torch.zeros(4, dtype=torch.bool))
        torch.testing.assert_close(m.logits(masked), logits[-1])
        return
    for t, s in enumerate(states):
        distribution = m.geometry_distribution(s, "F")
        assert distribution.mask.tolist() == [t >= 1, t >= 2, t >= 3]
        assert not components[t, ~distribution.mask].any()
        expected = -distribution.log_prob(g[t]) / max(1, min(t, 3))
        torch.testing.assert_close(geom[t], expected.double(), atol=1e-5, rtol=1e-5)


def test_observation_ownership_and_prefix():
    data = Data.__new__(Data)
    x = XYZ.numpy()
    data.seqs = {"id": AA}
    data.rows = {"obs": {"sequence_hash": "id"}}
    data.ca = {"obs": canonical(x)}
    data.g = {"obs": internal(x)}
    prefix, label, target = data.target("id", "obs", 3, True)
    assert prefix.t == 3 and label == 3
    torch.testing.assert_close(prefix.ca, XYZ[:3])
    torch.testing.assert_close(target, torch.from_numpy(internal(x)[3]))
    with pytest.raises(ValueError, match="ownership"):
        data.target("id", "other", 3, True)
    seq, _, g = data.target("id", None, 3, False)
    assert not seq.valid.any() and g is None
    with pytest.raises(ValueError, match="untracked"):
        CoordinateReader({}).check("unknown")


def test_trace_metrics():
    t = torch.arange(20, dtype=torch.float64)
    state = BuildState(tuple(AA), torch.stack([t.cos(), t.sin(), t], 1), 20)
    stats = trace_metrics(GeneratedProtein(state))
    assert stats["degenerate_bonds"] == 0
    assert stats["radius_of_gyration_A"] == pytest.approx(
        float(np.linalg.norm((state.ca - state.ca.mean(0)).numpy()) / np.sqrt(20))
    )


def test_unknown_checkpoint_rejected_before_torch_load(tmp_path, monkeypatch):
    path = tmp_path / "untrusted.pt"
    with pytest.raises(FileNotFoundError):
        load_selected(path)
    path.write_bytes(b"unknown")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unexpected deserialization"))
    with pytest.raises(ValueError, match="SHA-256"):
        load_selected(path)
    with pytest.raises(ValueError, match="expected"):
        scaled_model("J3")
