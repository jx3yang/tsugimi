"""Exercise both scoring formats and the paired gradient without GPU weights."""

import torch

from .focus import objective, render
from .pointwise import prompt


def main():
    row = {
        "query": "Request",
        "reference": ["Seed synopsis"],
        "cards": [[f"Name{i}", []] for i in range(8)],
        "plots": [f"Plot{i}" for i in range(8)],
        "pairs": [[0, 1], [0, 2], [1, 2]],
    }
    assert "Plot0" not in render(row, False, False)
    assert "Seed synopsis" in render(row, True, False)
    assert "Plot0" in render(row, True, True)
    assert "Name1" not in prompt(row, 0, True)
    assert "Plot0" in prompt(row, 0, True)
    assert "Plot0" not in prompt(row, 0, False)
    scores = torch.arange(8, dtype=torch.float32, requires_grad=True)
    pair = torch.stack([scores, scores.flip(0)])
    control = objective(pair, [row], True)
    weighted = objective(pair, [row])
    assert not torch.isclose(control, weighted)
    assert torch.isclose(
        weighted, objective(pair + torch.tensor([[1.0], [3.0]]), [row])
    )
    other = pair.detach().clone()
    other[1, 0] += 3
    assert objective(other, [row]) > weighted
    weighted.backward()
    assert (
        torch.isfinite(scores.grad).all() and scores.grad[0] < 0 and scores.grad[2] > 0
    )
    print("Evidence, mirrored scoring and weighted gradients passed.")


if __name__ == "__main__":
    main()
