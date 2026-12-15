"""Verify constrained sequence likelihood and prefix-dependent decoding."""

from itertools import permutations
from math import log

import torch

from .light_rank import sequence_loss


def main():
    # Conditional probabilities over the remaining labels must sum to
    # one across all 24 paths, even when the logits depend on the prefix.
    paths = torch.tensor(list(permutations(range(4))))[:, :3]
    z = torch.zeros(24, 3, 4, requires_grad=True)
    loss = sequence_loss(z, paths)
    torch.testing.assert_close(loss * 3, torch.tensor(log(24.0)))
    loss.backward()
    assert torch.isfinite(z.grad).all()
    prior = torch.nn.functional.one_hot(paths, 4).float()
    assert (z.grad[:, 1] * prior[:, 0]).abs().max() == 0
    torch.manual_seed(42)
    weights = torch.randn(4, 4)
    logits = torch.cat([z.detach()[:, :1], prior[:, :2] @ weights], dim=1)
    p = sum(
        torch.exp(-3 * sequence_loss(a[None], b[None]))
        for a, b in zip(logits, paths, strict=True)
    )
    torch.testing.assert_close(p, torch.tensor(1.0))
    print("24 permutations, prefix masking and finite gradients passed")


if __name__ == "__main__":
    main()
