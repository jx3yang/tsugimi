"""Check LoRA training and restoration with a tiny random Qwen3, offline on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from .student import attach, fit, restore, scores


def run():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
    )
    model = Qwen3ForCausalLM(config).eval()
    clone = Qwen3ForCausalLM(config).eval()
    clone.load_state_dict(model.state_dict())
    tokens = [[3, 4, 5], [3, 4, 5, 7]]
    labels = torch.arange(10, 18)
    original = scores(model, tokens, labels, 0).detach()
    torch.testing.assert_close(original[0], scores(model, tokens[:1], labels, 0)[0])
    params = attach(model)
    torch.testing.assert_close(original, scores(model, tokens, labels, 0))
    rows = [{"pairs": [[0, 1], [0, 2]]} for _ in tokens]
    fit(model, params, tokens, rows, labels, 0)
    tuned = scores(model.eval(), tokens, labels, 0).detach()
    assert (tuned[:, 0] - tuned[:, 1]).mean() > (original[:, 0] - original[:, 1]).mean()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "weights.safetensors"
        save_file({k: v.detach() for k, v in params.items()}, path)
        restore(attach(clone), path)
        torch.testing.assert_close(scores(clone.eval(), tokens, labels, 0), tuned)
    # Compare the multi-position readout to independent causal prefixes.
    sentence = list(range(1, 12))
    pair = torch.tensor([10, 11])
    positions = list(range(3, 11))
    joint = scores(model, [(sentence, positions)], pair, 0)
    assert joint.shape == (1, 8)
    for i, end in enumerate(positions):
        single = scores(model, [(sentence[: end + 1], [end])], pair, 0)
        torch.testing.assert_close(joint[0, i], single[0, 0])
    print("Training, adapter reload and causal scoring succeeded.")


if __name__ == "__main__":
    run()
