"""One-row numerical reference used by the frozen E1 formatting fixtures."""

import torch

from .cases import DOSE


def eligible(sampled, close_id, budget):
    return bool(sampled and sampled[-1] == close_id and len(sampled) < budget)


def transfer(weights, visible, donor, recipient, requested=None):
    """Redistribute an H-by-K probability row. Unusable heads receive a zero transfer."""
    if (
        weights.ndim != 2
        or set(donor) & set(recipient)
        or len(set(donor)) != len(donor)
        or len(set(recipient)) != len(recipient)
    ):
        raise ValueError("expected disjoint unique span positions")
    if not weights.isfinite().all() or (weights < 0).any() or (weights[:, ~visible] != 0).any():
        raise ValueError("invalid probability row")
    if any(i < 0 or i >= weights.shape[1] for i in [*donor, *recipient]):
        raise ValueError("span out of bounds")
    p = weights.float()
    out = p.clone()
    dm = p[:, donor].sum(-1)
    rm = p[:, recipient].sum(-1)
    req = DOSE * dm if requested is None else torch.as_tensor(requested, device=p.device).expand_as(dm)
    if (req < 0).any() or not req.isfinite().all():
        raise ValueError("invalid dose")
    ok = (dm > 0) & (rm > 0)
    moved = torch.where(ok, torch.minimum(req, dm), 0.0)
    out[:, donor] = p[:, donor] * (1 - moved / dm.masked_fill(dm == 0, 1))[:, None]
    out[:, recipient] = p[:, recipient] * (1 + moved / rm.masked_fill(rm == 0, 1))[:, None]
    return out, dict(requested=req, achieved=moved, clipped=req > moved, zero_mass=~ok)


def arm_weights(p, visible, spans, high, arm):
    lo = 1 - high
    # A shared feasible mass makes aligned and neutral sham strictly mass-matched.
    wanted = DOSE * p[:, spans[lo]].float().sum(-1)
    if arm == "zero":
        return transfer(p, visible, spans[lo], spans[high], wanted * 0)
    if arm == "reversed":
        return transfer(p, visible, spans[high], spans[lo])
    if arm not in ("aligned", "sham"):
        raise ValueError(arm)
    capacity = p[:, spans[2 + lo]].float().sum(-1)
    paired = torch.minimum(wanted, capacity)
    for idx in (high, 2 + high):
        paired = torch.where(p[:, spans[idx]].sum(-1) > 0, paired, 0.0)
    offset = 2 if arm == "sham" else 0
    out, r = transfer(p, visible, spans[offset + lo], spans[offset + high], paired)
    r.update(requested=wanted, clipped=wanted > r["achieved"])
    return out, r
