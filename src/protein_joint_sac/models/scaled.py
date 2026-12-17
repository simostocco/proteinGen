"""CPU construction of the four scaled E016 actors from scaled_bc.model."""

import torch

from .dense_geometry_attention import ModelConfig
from .joint_actor import JointActor
from .sequence_only_actor import SequenceOnlyActor


def scaled_model(name: str) -> JointActor | SequenceOnlyActor:
    """Return a seed-42 initialized actor without advancing the caller's CPU RNG."""
    if name not in ("S1", "S2", "J1", "J2"):
        raise ValueError("expected S1, S2, J1 or J2")
    config = ModelConfig(width=352, heads=8, layers=8, ffn_mult=4, chemistry=name == "J2", backend="sdpa")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(42)
        if name.startswith("J"):
            return JointActor(config)
        actor = SequenceOnlyActor(config)
        actor.encoder.pair.requires_grad_(False)
        return actor
