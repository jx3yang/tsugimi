"""Train only Jina's shared projector on whole-list pre-projection states."""

import copy

import torch
from torch.nn import functional as F


def states(hidden, ids, size):
    if hidden.shape != (1, ids.numel(), 1024) or ids.shape != hidden.shape[:2]:
        raise ValueError("Expected one contextual hidden sequence")
    docs = ids == 151670
    query = ids == 151671
    if (
        size < 1
        or docs.sum() != size
        or query.sum() != 1
        or query.nonzero()[0, 1] <= docs.nonzero()[-1, 1]
    ):
        raise ValueError("Malformed marker layout")
    # Query first. Preserve physical passage order.
    return torch.cat((hidden[query], hidden[docs])).detach()


def cosine(head, x):
    # Retain the release BF16 forward pass even with FP32 master weights.
    if x.dtype != torch.bfloat16:
        raise ValueError("Expected pinned BF16 marker states")
    # Native projection separates each single query from its passages. Combining
    # them changes BF16 GEMM rounding even though the real-valued map is linear.
    first, second = head[0].weight.bfloat16(), head[2].weight.bfloat16()

    def project(rows):
        return F.linear(F.linear(rows, first).relu(), second).float()

    projected = torch.stack(
        [torch.cat((project(row[:1]), project(row[1:]))) for row in x]
    )
    if not torch.isfinite(projected).all() or (projected.norm(dim=-1) == 0).any():
        raise ValueError("Invalid projected embedding")
    return F.cosine_similarity(projected[:, :1], projected[:, 1:], dim=-1)


def objective(scores, frozen, gains, valid):
    if (
        scores.ndim != 2
        or scores.shape != gains.shape
        or valid.shape != gains.shape
        or frozen.shape != scores.shape
        or valid.dtype != torch.bool
        or not all(torch.isfinite(t).all() for t in (scores, frozen, gains))
        or (gains < 0).any()
    ):
        raise ValueError("Invalid listwise observations")
    observed = gains.masked_fill(~valid, 0)
    total = observed.sum(1, keepdim=True)
    if (total <= 0).any():
        raise ValueError("No supported synopsis")

    def distribution(x):
        return (
            (x / 0.05)
            .masked_fill(~valid, -torch.inf)
            .log_softmax(1)
            .masked_fill(~valid, 0)
        )

    logq = distribution(scores)
    logr = distribution(frozen.detach())
    ce = -(observed / total * logq).sum(1).mean()
    kl = (logr.exp() * (logr - logq)).sum(1).mean()
    return ce, kl


def train(release, x, gains, valid, seed, epochs=5):
    """Yield successive checkpoints. Inputs are detached, with the query in slot zero."""
    if x.shape != (len(gains), gains.size(1) + 1, 1024) or x.requires_grad:
        raise ValueError("Wrong state layout")
    head = copy.deepcopy(release).float().requires_grad_(True)
    if {k: tuple(v.shape) for k, v in head.named_parameters()} != {
        "0.weight": (512, 1024),
        "2.weight": (512, 512),
    }:
        raise ValueError("Unexpected projector")
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-5, weight_decay=0.01)
    with torch.no_grad():
        ref = torch.cat([cosine(release, part) for part in x.split(16)])
    for _ in range(epochs):
        history = torch.zeros(2)
        for ix in torch.randperm(len(x), generator=rng).split(16):
            opt.zero_grad(set_to_none=True)
            scores = cosine(head, x[ix])
            ce, kl = objective(scores, ref[ix], gains[ix], valid[ix])
            (ce + 0.1 * kl).backward()
            for p in head.parameters():
                if p.grad is None or not p.grad.norm().item():
                    raise ValueError("Missing gradient")
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            history += torch.tensor([ce.item(), kl.item()]) * len(ix)
        yield head, (history / len(x)).tolist()
