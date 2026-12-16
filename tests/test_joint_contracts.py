"""CPU contract checks for the E016 prefix shared by J1 and J2."""

import pytest
import torch

from protein_joint_sac.contracts import AA, BuildState, PlanRef
from protein_sequence_generation.vocabulary import CANONICAL_AMINO_ACIDS


def test_literal_observation():
    assert tuple(AA) == CANONICAL_AMINO_ACIDS
    state = BuildState(("A", "C"), torch.zeros(2, 3), 20, torch.tensor([True, False]))
    assert state.t == 2 and state.valid.tolist() == [True, False]
    assert state.geometry_version == "ca_internal_signed_v1"
    with pytest.raises(ValueError, match="native"):
        PlanRef("NATIVE")


@pytest.mark.parametrize(
    "change, error",
    [
        ({"ca": torch.zeros(20, 3)}, "prefix"),
        ({"ca": torch.full((1, 3), torch.nan)}, "finite"),
        ({"valid": torch.ones(2, dtype=torch.bool)}, "validity"),
        ({"geometry_version": "unsigned"}, "geometry version"),
        ({"residues": ("X",)}, "canonical20"),
        ({"N": 501}, "N20"),
    ],
)
def test_incompatible_observation(change, error):
    fields = {"residues": ("A",), "ca": torch.zeros(1, 3), "N": 20}
    with pytest.raises(ValueError, match=error):
        BuildState(**(fields | change))
