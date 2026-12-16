"""Position-level scores for canonical residue targets."""
import torch


def score_positions(logits, targets, vocabulary):
    z = logits.double()
    ids = torch.tensor(vocabulary.canonical_ids, device=z.device)
    if not torch.isfinite(z).all() or not torch.isin(targets, ids).all():
        raise ValueError("Expected finite logits and canonical targets")
    # Center before reduction to avoid subtracting two large normalizers.
    z = z - z.amax(-1, keepdim=True)
    full = z.logsumexp(-1)
    canonical = z.index_select(-1, ids)
    restricted = canonical.logsumexp(-1)
    target = z.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return full-target, restricted-target, restricted-full
