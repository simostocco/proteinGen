"""Exercise the actual scaled E016 actors on a synthetic CPU prefix."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch

from protein_joint_sac.contracts import GEOMETRY_VERSION, BuildState
from protein_joint_sac.models.scaled import scaled_model

ROOT = Path(__file__).resolve().parents[2]


def load_selected(path: Path):
    """Only accept the two recorded, locally authorized joint states."""
    records = json.loads((ROOT / "docs/publication/scaled_e016.json").read_text())["selected_states"]
    with path.open("rb") as stream:
        data = stream.read(149_984_271 + 1)  # Bound reads to the recorded file size plus one.
    digest = hashlib.sha256(data).hexdigest()
    name = next((key for key in ("J1", "J2") if records[key]["sha256"] == digest), None)
    if name is None:
        raise ValueError("expected the recorded J1 or J2 checkpoint SHA-256")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    frozen = json.loads((ROOT / "configs/e016_scaled10m/FROZEN.json").read_text())[name]
    lineage = state["lineage"]
    if lineage["config"] != frozen or lineage["geometry_version"] != GEOMETRY_VERSION or state["update"] != 10_000:
        raise ValueError("incompatible scaled E016 lineage")
    actor = scaled_model(name)
    torch.testing.assert_close(state["model"]["chemistry"], actor.chemistry, rtol=0, atol=0)
    actor.load_state_dict(state["model"], strict=True)
    return name, actor


@torch.inference_mode()
def show(name, actor, weights):
    xyz = torch.tensor([[0, 0, 0], [3.8, 0, 0], [4, 3.8, 0], [3, 4, 3.6]], dtype=torch.float64)
    prefix = BuildState(tuple("ACDE"), xyz, 20)
    actor.eval()
    logits = actor.logits(prefix)
    geometry = actor.geometry_distribution(prefix, "F")
    print(
        json.dumps(
            {
                "model": name,
                "weights": weights,
                "input": "synthetic prefix",
                "logits": logits.tolist(),
                "conditioned_on": "F",
                "latent_mu": geometry.mu.tolist(),
                "latent_log_std": geometry.log_std.tolist(),
                "mask": geometry.mask.tolist(),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="trusted selected local J1 or J2 checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.checkpoint is None:
        for name in ("J1", "J2"):
            show(name, scaled_model(name), "initialized seed 42")
    else:
        try:
            show(*load_selected(args.checkpoint), "selected update 10000")
        except (OSError, ValueError) as error:
            parser.error(str(error))
