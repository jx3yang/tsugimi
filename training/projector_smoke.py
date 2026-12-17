"""Offline verification with small synthetic stories and the pinned Jina checkpoint."""

import copy
import io
import json

import torch
from tokenizers import Tokenizer

from .jina_contract import vendor
from .jina_release import encode
from .pretrained import OPTIONS, check
from .projector import cosine, states, train

STORIES = [
    "A starship crew rescues a stranded astronaut on Mars.",
    "A pastry chef enters a baking competition in Paris.",
    "A detective solves a murder on a train.",
    "A shy pianist performs a concert in Vienna.",
    "A robot protects the last tree on Earth.",
    "Two sisters learn to surf during a summer holiday.",
    "A wizard teaches dragons to fly.",
    "A girl joins a high school baseball team.",
]


def main():
    path, tok, module = vendor()
    raw = Tokenizer.from_file(str(path / "tokenizer.json"))
    raw.no_padding()
    raw.no_truncation()
    model, info = module.JinaForRanking.from_pretrained(path, **OPTIONS)
    check(info)
    model.eval().requires_grad_(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    rows = []
    gains = []
    with torch.no_grad():
        for i, q in enumerate(STORIES):
            docs = STORIES[2:] + STORIES[:2]
            if i % 2:
                docs.reverse()
            docs.append("")
            ids, _ = encode(tok, raw, module, model, q.rstrip(".") + "!", docs)
            t = torch.tensor([ids], device=device)
            native = model(input_ids=t)
            h = model.model(input_ids=t, use_cache=False).last_hidden_state
            x = states(h, t, len(docs))
            scores = cosine(model.projector, x[None])[0]
            ref = torch.tensor(
                model._calculate_cosine_scores(
                    native.query_embeds[0].float().cpu().numpy(),
                    native.doc_embeds[0].float().cpu().numpy(),
                )[0]
            )
            torch.testing.assert_close(scores.cpu(), ref.float(), rtol=0, atol=1e-4)
            if docs[scores.argmax()] != q:
                raise ValueError("Identity probe failed")
            print(i, len(ids), scores.tolist(), flush=True)
            rows.append(x.cpu())
            gains.append([float(d == q) for d in docs])
    model.cpu()
    x = torch.stack(rows)
    y = torch.tensor(gains)
    valid = torch.ones_like(y, dtype=torch.bool)
    valid[:, -1] = False
    history = []
    for head, loss in train(model.projector, x, y, valid, 17, epochs=15):
        history.append(loss)
    buf = io.BytesIO()
    torch.save(head.state_dict(), buf)
    buf.seek(0)
    restored = torch.load(buf, weights_only=True)
    before = cosine(head, x).detach()
    head = copy.deepcopy(model.projector).float()
    head.load_state_dict(restored)
    torch.testing.assert_close(before, cosine(head, x), rtol=0, atol=0)
    if history[-1][0] >= history[0][0] or any(
        p.grad is not None for p in model.parameters()
    ):
        raise ValueError("Frozen backbone or training failure")
    print(json.dumps(history))


if __name__ == "__main__":
    main()
