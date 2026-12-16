"""Create private blind examples and join diagnostic orders only after judging."""

import argparse
import html
import json
from pathlib import Path

from evals.retrieval.jina_snapshot import INPUT, cases
from evals.retrieval.matched import fingerprint

EXAMPLES = (0, 1, 3)


def teacher_order(answer):
    order = answer["order"]
    if (
        not isinstance(order, list)
        or not all(type(i) is int for i in order)
        or sorted(order) != list(range(100))
    ):
        raise ValueError("Expected a complete zero-based teacher permutation")
    return order


def prepare(root):
    root.mkdir(exist_ok=False)
    for i, (_, q, items) in enumerate(cases()):
        if i in EXAMPLES:
            folder = root / str(i)
            folder.mkdir()
            (folder / "request.json").write_text(q)
            (folder / "cards.jsonl").write_text("\n".join(items) + "\n")


def render(root, rich, hybrid):
    from .jina_contract import vendor

    _, tok, module = vendor()
    trace = [
        json.loads(line)
        for line in (rich / "forward.jsonl").read_text().splitlines()[:4]
    ]
    controls = json.loads(hybrid.read_text())
    pools = {
        r["qid"]: r["ids"] for r in map(json.loads, INPUT.read_text().splitlines())
    }
    pages = []
    for i, (qid, q, items) in enumerate(cases()):
        if i not in EXAMPLES:
            continue
        folder = root / str(i)
        if (folder / "request.json").read_text() != q or (
            folder / "cards.jsonl"
        ).read_text().splitlines() != items:
            raise ValueError("Teacher evidence mismatch")
        answer = json.loads((folder / "teacher.json").read_text())
        order = teacher_order(answer)
        text = module.format_docs_prompts_func(
            q,
            items,
            special_tokens={
                "doc_embed_token": "<|embed_token|>",
                "query_embed_token": "<|rerank_token|>",
            },
        )
        row = trace[i]
        if (qid, fingerprint(text), len(tok.encode(text))) != (
            row["qid"],
            row["prompt"],
            row["tokens"],
        ):
            raise ValueError("Wrong Jina prompt")
        (folder / "jina-prompt.txt").write_text(text)
        scores = [row["scores"], controls["scores"][qid]]
        parts = controls["components"][qid]
        embedding = sorted(
            range(100), key=lambda k: (-parts[k]["embedding"], pools[qid][k])
        )
        orders = [
            sorted(range(100), key=s.__getitem__, reverse=True) for s in scores
        ] + [order]
        cards = list(map(json.loads, items))
        output = [
            {
                "input_index": k,
                "historical_hybrid_rank": k + 1,
                "title": c["title"],
                "status": c["status"],
                "jina_score": scores[0][k],
                "hybrid_score": scores[1][k],
                "hybrid_contributions": parts[k],
                "embedding_rank": embedding.index(k) + 1,
                "embedding_cosine": parts[k]["embedding"] / 0.35,
                "jina_rank": orders[0].index(k) + 1,
                "hybrid_rank": orders[1].index(k) + 1,
                "teacher_rank": order.index(k) + 1,
            }
            for k, c in enumerate(cards)
        ]
        (folder / "comparison.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2)
        )
        query = json.loads(q)
        name = html.escape(query["query"])
        print(name)
        for method in orders:
            print([cards[k]["title"] for k in method[:5]])
        content = [
            f"<article><h2>{name}</h2><p>100 candidates · {row['tokens']:,} Jina tokens · original order</p>"
        ]
        for file, label in (
            ("request.json", "Reference"),
            ("cards.jsonl", "100 cards"),
            ("jina-prompt.txt", "Jina prompt"),
            ("teacher.json", "Teacher output"),
            ("comparison.json", "All scores"),
        ):
            content.append(f'<a href="{i}/{file}">{label}</a> ')
        content.append('<div class="grid">')
        for method, positions in zip(
            ("Jina v3.5", "Card hybrid", "GPT-6.3 Astra", "Historical hybrid"),
            [*orders, list(range(100))],
            strict=True,
        ):
            content.append(f"<section><h3>{method}</h3><ol>")
            for k in positions[:5]:
                content.append(
                    f'<li><a href="#card{i}-{k}">{html.escape(cards[k]["title"])}</a></li>'
                )
            content.append("</ol></section>")
        content.append(
            "</div><p><b>Teacher explanation</b> "
            + html.escape(answer["reason"])
            + "</p>"
        )
        content.append(
            "<details><summary>Reference card</summary><pre>"
            + html.escape(json.dumps(query, ensure_ascii=False, indent=2))
            + "</pre></details>"
        )
        content.append(
            "<table><thead><tr><th>Historical</th><th>Title and full card</th><th>Jina</th><th>Hybrid</th><th>Teacher</th><th>MiniLM only</th></tr></thead><tbody>"
        )
        for k in order:
            c = cards[k]
            content.append(
                f'<tr id="card{i}-{k}"><td>#{k + 1}</td><td><details><summary>{html.escape(c["title"])} · {html.escape(c["status"] or "Unknown")}</summary><pre>{html.escape(json.dumps(c, ensure_ascii=False, indent=2))}</pre></details></td>'
            )
            for j, ranks in enumerate(orders):
                value = f"<small>{scores[j][k]:.6f}</small>" if j < 2 else ""
                if j == 1:
                    info = html.escape(
                        " + ".join(f"{label} {v:.4f}" for label, v in parts[k].items())
                    )
                    value = f"<details><summary>{value}</summary>{info}</details>"
                content.append(f"<td>#{ranks.index(k) + 1}{value}</td>")
            content.append(
                f"<td>#{embedding.index(k) + 1}<small>{parts[k]['embedding'] / 0.35:.6f}</small></td></tr>"
            )
        pages.append("".join(content) + "</tbody></table></article>")
    (root / "index.html").write_text(HEADER + "".join(pages))


HEADER = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tsugimi · Three listwise examples</title>
<style>
body{margin:auto;max-width:1120px;padding:3vw;background:#f7f8fb;color:#1d2737;font:16px/1.55 system-ui}
h1,h2,h3{line-height:1.2}h1{letter-spacing:-.04em}article{padding-top:2em}a{color:#135e69;margin-right:.6em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:20px}
section,table{background:white;border-radius:12px}section{padding:0 18px}li{margin-bottom:6px}
table{margin-top:16px;width:100%;border-collapse:collapse}th,td{padding:9px;text-align:left;border-bottom:1px solid #dde3ed}
th{position:sticky;top:0;background:#143448;color:white}tr:target{background:#fff1bf}tr{scroll-margin-top:60px}
small{display:block;color:#4c6172}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-width:50vw}
</style><h1>Tsugimi · Three examples</h1>
<p>One reference and 100 shared cards per request. No synopsis. Jina scores by cosine similarity.
The hybrid uses genre and tag overlap, MiniLM genre similarity and catalog adjustments.
One isolated GPT-6.3 Astra agent per request returned a permutation. These examples are diagnostic judgments.</p>
<p>The historical hybrid selected the pool using description vectors and catalog-wide data. Its ranking gives the input order.
The teacher was asked to rank by relevance from the supplied fields and ignore presentation order.
The Attack on Titan judge chose to demote all upcoming titles. No common availability rule was enforced.</p>
<p>Tables follow teacher order. JSON indices start at zero. Ranks start at one.
The MiniLM column uses only genre cosine, with title fallback and ascending ID for ties. Numbers below ranks use different scales. Select any title to inspect its metadata.</p>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--render", type=Path, nargs=2, metavar=("JINA", "HYBRID"))
    args = p.parse_args()
    if args.render:
        render(args.root, *args.render)
    else:
        prepare(args.root)
