"""Position-level scores for canonical residue targets."""

import torch


def score_positions(logits, targets, vocabulary):
    """Return full CE, canonical CE and log canonical mass for each unpadded position."""
    if logits.ndim != 2 or logits.shape[1] != len(vocabulary.tokens):
        raise ValueError("Expected logits of shape [positions, vocabulary size]")
    if targets.shape != (logits.shape[0],):
        raise ValueError("Expected one target per position in a 1D tensor")
    if not logits.is_floating_point() or targets.dtype != torch.int64:
        raise ValueError("Expected floating logits and int64 targets")
    if logits.device != targets.device:
        raise ValueError("Logits and targets must be on the same device")

    ids = torch.tensor(vocabulary.canonical_ids, device=logits.device)
    if not torch.isfinite(logits).all() or not torch.isin(targets, ids).all():
        raise ValueError("Expected finite logits and canonical targets")

    # Normalize independently so a dominant special token cannot erase residue differences.
    z = logits.double()
    full = z.log_softmax(-1)
    special = torch.ones(z.shape[1], dtype=torch.bool, device=z.device)
    special[ids] = False
    restricted = z.masked_fill(special, -torch.inf).log_softmax(-1)
    log_mass = full.index_select(-1, ids).logsumexp(-1)
    index = targets[:, None]
    return -full.gather(1, index).squeeze(1), -restricted.gather(1, index).squeeze(1), log_mass
