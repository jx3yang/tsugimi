"""Independent, CUDA short Jina release trace and one gradient update."""

import copy
import math


def audit():
    from importlib import import_module

    torch = import_module("torch")
    F = import_module("torch.nn.functional")
    candidate = import_module("training.projector")
    vendor = import_module("training.jina_contract").vendor
    mod = import_module("training.pretrained")
    OPTIONS, check = mod.OPTIONS, mod.check

    path, tok, module = vendor()
    model, info = module.JinaForRanking.from_pretrained(path, **OPTIONS)
    check(info)
    model.cuda().requires_grad_(False).eval()
    model._tokenizer = tok
    projector = copy.deepcopy(model.projector).float().requires_grad_(True)
    assert sum(p.numel() for p in projector.parameters()) == 786432
    texts = [
        "Two astronauts stranded in orbit repair their damaged spacecraft.",
        "An aspiring baker competes in a national pastry championship.",
        "",
    ]
    queries = [
        "Stranded astronauts must repair a spacecraft.",
        "A young baker enters a pastry competition.",
    ]
    inputs = []
    for i, query in enumerate(queries):
        for order in ((0, 1, 2), (2, 1, 0)):
            docs = [texts[j] for j in order]
            prompt = module.format_docs_prompts_func(
                query, docs, special_tokens=model.special_tokens
            )
            ids = tok.encode(prompt, truncation=False)
            assert ids.count(151670) == 3 and ids.count(151671) == 1
            assert ids.index(151671) > max(k for k, t in enumerate(ids) if t == 151670)
            with torch.no_grad():
                out = model._compute_single_batch(query, docs)
                assert out.logits is None
                states = out.hidden_states[-1][0]
                markers = states[
                    [k for k, t in enumerate(ids) if t in (151670, 151671)]
                ]
                native = model._calculate_cosine_scores(
                    out.query_embeds[0].float().cpu().numpy(),
                    out.doc_embeds[0].float().cpu().numpy(),
                )[0]
                projected = torch.cat(
                    (model.projector(markers[:-1]), model.projector(markers[-1:]))
                ).float()
                cosine = F.cosine_similarity(projected[-1:], projected[:-1])
                torch.testing.assert_close(
                    cosine, torch.as_tensor(native, device="cuda"), rtol=0, atol=1e-5
                )
                p = projector(markers.float())
                fp32 = F.cosine_similarity(p[-1:], p[:-1])
                assert order[int(cosine.argmax())] == order[int(fp32.argmax())] == i
                print(
                    i,
                    order,
                    len(ids),
                    cosine.tolist(),
                    "fp32 error",
                    float((fp32 - cosine).abs().max()),
                    flush=True,
                )
                x = candidate.states(
                    states[None], torch.tensor([ids], device="cuda"), 3
                )
                torch.testing.assert_close(x, markers.roll(1, 0))
                scores = candidate.cosine(projector, x[None])[0]
                torch.testing.assert_close(
                    scores, torch.as_tensor(native, device="cuda"), rtol=0, atol=1e-5
                )
                inputs.append((markers, order.index(i), order.index(2)))

    def objective():
        losses = []
        for states, target, missing in inputs:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embeds = torch.cat((projector(states[:-1]), projector(states[-1:])))
            v = F.normalize(embeds.float())
            logits = v[:-1] @ v[-1] / 0.05
            valid = torch.arange(3, device="cuda") != missing
            losses.append(logits[valid].logsumexp(0) - logits[target])
        return torch.stack(losses).mean()

    before = objective()
    before.backward()
    norms = [p.grad.norm().item() for p in projector.parameters()]
    assert all(math.isfinite(n) and n > 0 for n in norms)
    assert all(p.grad is None for p in model.parameters())
    torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
    torch.optim.AdamW(projector.parameters(), lr=3e-5).step()
    after = objective()
    x = torch.stack([m.roll(1, 0) for m, _, _ in inputs])
    gains = torch.tensor(
        [[float(i == j) for i in range(3)] for _, j, _ in inputs], device="cuda"
    )
    valid = torch.tensor(
        [[i != k for i in range(3)] for _, _, k in inputs], device="cuda"
    )
    head, loss = next(candidate.train(model.projector, x, gains, valid, 17))
    assert abs(loss[0] - before.item()) < 1e-5 and abs(loss[1]) < 1e-5
    for a, b in zip(head.parameters(), projector.parameters(), strict=True):
        print("max parameter delta", (a - b).abs().max().item())
    print(
        "candidate mean positive cosine",
        candidate.cosine(head, x)[gains.bool()].mean().item(),
    )
    assert (
        candidate.cosine(head, x)[gains.bool()].mean()
        > candidate.cosine(model.projector, x)[gains.bool()].mean()
    )
    try:
        candidate.states(states[None], torch.tensor([ids], device="cuda"), 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Corrupted marker count accepted")
    print("gradient norms", norms, "CE before/after", before.item(), after.item())
    assert after.item() < before.item()


if __name__ == "__main__":
    audit()
