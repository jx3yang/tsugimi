"""Render real studio searches only after matching CLI, HTTP and visible results."""

import argparse
import io
import json
import math
import subprocess
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIF = ROOT / "docs/tsugimi-demo.gif"
MANIFEST = ROOT / "docs/demo.json"
QUERIES = ("Anime like Attack on Titan", "Anime like Hyouka")
METHOD = "tuned"
K = 5


def source_files():
    yield "scripts/experiment"
    yield "scripts/demo_capture.py"
    yield "training/studio.html"
    yield "training/twilight.webp"
    for name in (
        "tuned",
        "studio",
        "experiment",
        "projector",
        "projector_cache",
        "cf_jina",
        "cf_fusion",
        "cf_graph",
        "fusion",
        "jina_release",
        "semantic_heads",
        "jina_contract",
        "ranker_assets",
        "union_replay",
        "reference_search",
        "candidate_pool",
    ):
        yield f"training/{name}.py"
    for name in (
        "recommend",
        "intent",
        "channels",
        "franchise",
        "vectors",
        "retrieval",
    ):
        yield f"src/tsugimi/{name}.py"
    yield "evals/retrieval/metadata_diagnosis.py"
    yield "evals/retrieval/jina_ablation.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint():
    sources = {s: digest(ROOT / s) for s in source_files()}
    return sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def verify(query, cli, request, api, rendered):
    if request != {"query": query, "method": METHOD, "k": K} or cli["query"] != query:
        raise ValueError("Demo query or method changed")
    if any(api[key] != cli[key] for key in ("query", "candidates", "reference")):
        raise ValueError("Different resolved query or shortlist size")
    if set(api["results"]) != {METHOD} or set(cli["ranked_ids"]) != {METHOD}:
        raise ValueError("Expected a single ranking")
    ids = cli["ranked_ids"][METHOD]
    cards = api["results"][METHOD]
    titles = [c["title"] + (" [upcoming]" if c["upcoming"] else "") for c in cards]
    if (
        len(ids) != K
        or len(set(ids)) != K
        or ids != [c["id"] for c in cards]
        or cli[METHOD] != titles
    ):
        raise ValueError("CLI and studio rankings differ")
    expected = [[c["id"], c["title"], f"{n:02d}"] for n, c in enumerate(cards, 1)]
    if rendered != expected:
        raise ValueError("Displayed rankings differ from studio response")
    return {
        "query": query,
        "reference": cli["reference"],
        "candidates": cli["candidates"],
        "ranked_ids": ids,
        "titles": titles,
    }


def capture(page, url, rows):
    from PIL import Image

    frames, durations, entries = [], [], []

    def snap(ms):
        frames.append(
            Image.open(io.BytesIO(page.screenshot(caret="hide"))).convert("RGB")
        )
        durations.append(ms)

    for query, cli in zip(QUERIES, rows, strict=True):
        page.goto(url, wait_until="networkidle")
        page.locator("#count").select_option(str(K))
        field = page.locator("#query")
        field.focus()
        snap(450)
        for i in range(0, len(query), 3):
            page.keyboard.insert_text(query[i : i + 3])
            snap(120)
        page.locator("#submit").hover()
        snap(380)
        with page.expect_response(url + "v1/recommend", timeout=120000) as event:
            page.locator("#submit").click()
            snap(750)
        response = event.value
        if not response.ok:
            raise ValueError(f"Studio failed with HTTP {response.status}")
        api = response.json()
        page.locator("#lists h4").first.wait_for()
        listing = page.locator(f'#lists section[data-method="{METHOD}"]')
        if (
            field.input_value() != query
            or page.locator("#lists section").count() != 1
            or page.locator("#heading").inner_text() != "Like " + cli["reference"]
        ):
            raise ValueError("Studio presentation mismatch")
        rendered = listing.locator("li").evaluate_all("""rows => rows.map(r => [
            Number(r.dataset.id),r.querySelector('h4').innerText,r.querySelector('.number').innerText
        ])""")
        entries.append(
            verify(query, cli, response.request.post_data_json, api, rendered)
        )
        snap(680)
        top = round(page.locator("#heading").bounding_box()["y"]) - 14
        for n in range(1, 17):
            page.evaluate(
                "y=>window.scrollTo(0,y)",
                round(top * (1 - math.cos(math.pi * n / 16)) / 2),
            )
            snap(40 if n < 16 else 3800)
        bounds = listing.bounding_box()
        if (
            bounds["y"] < 0
            or bounds["y"] + bounds["height"] > page.viewport_size["height"]
        ):
            raise ValueError("Some recommendations would be clipped")
    return frames, durations, entries


def encode(frames, durations):
    from PIL import Image

    # Use one palette for static gradients and type so they stay stable across frames.
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 2))
    sample.paste(frames[0])
    sample.paste(frames[-1], (0, frames[0].height))
    palette = sample.quantize(colors=256)
    indexed = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames
    ]
    out = io.BytesIO()
    indexed[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        optimize=False,
        disposal=1,
    )
    return out.getvalue()


def main():
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--chrome")
    p.add_argument("--cli", type=Path, help="Fresh JSON from the exact CLI invocation")
    args = p.parse_args()
    source = fingerprint()
    rows = json.loads(
        args.cli.read_text()
        if args.cli
        else subprocess.check_output(
            [
                ROOT / "scripts/experiment",
                "--method",
                METHOD,
                "--k",
                str(K),
                "--json",
                *QUERIES,
            ],
            cwd=ROOT,
        )
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.chrome, args=["--disable-gpu"]
        )
        page = browser.new_page(
            viewport={"width": 1056, "height": 864}, device_scale_factor=1
        )
        frames, durations, entries = capture(
            page, f"http://127.0.0.1:{args.port}/", rows
        )
        browser.close()
    gif = encode(frames, durations)
    if fingerprint() != source:
        raise ValueError("Ranking or presentation changed while capturing")
    manifest = {
        "method": METHOD,
        "k": K,
        "queries": entries,
        "source_sha256": source,
        "model_sha256": digest(ROOT / ".tsugimi/cf-tuned-v1/scores.json"),
        "gif_sha256": sha256(gif).hexdigest(),
    }
    GIF.write_bytes(gif)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
