"""Check list likelihood against exhaustive three-item probabilities on CPU."""

from itertools import permutations
from math import factorial, log

import torch

from .list_mle import list_mle, present


def main():
    logits = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
    perms = torch.tensor(list(permutations(range(3))))
    nll = torch.stack([list_mle(logits, t[None, None, :]) for t in perms])
    torch.testing.assert_close((-nll).exp().sum(), torch.tensor(1.0))
    assert nll.argmin().item() == 0 and nll.argmax().item() == 5
    nll[0].backward()
    assert logits.grad[0, 0] < 0 and logits.grad[0, -1] > 0
    row = {
        "cards": list(range(8)),
        "targets": [list(range(8)), list(range(7, -1, -1))],
        "query": "demo",
    }
    order = [2, 4, 5, 6, 1, 3, 0, 7]
    _, targets = present(row, order)
    z = torch.arange(8).float()[None, :]
    reference = list_mle(z, torch.tensor([row["targets"]]))
    torch.testing.assert_close(
        reference, list_mle(z[:, order], torch.tensor([targets]))
    )
    torch.testing.assert_close(
        list_mle(z * 0, torch.tensor([targets])), torch.tensor(log(factorial(8)))
    )
    print(
        "ListMLE normalization, gradient direction, shuffle and uniform likelihood passed"
    )


if __name__ == "__main__":
    main()
