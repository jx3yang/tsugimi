"""Local, optional MS MARCO English query–passage reranking."""

from importlib import import_module
from pathlib import Path

from .minilm import verify

REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {
    "model.onnx": (
        "onnx/model_quint8_avx2.onnx",
        "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
}


class CrossEncoder:
    def __init__(self, path: Path):
        assets = {
            name: verify(path / name, digest) for name, (_, digest) in FILES.items()
        }
        ort = import_module("onnxruntime")
        ort.disable_telemetry_events()
        self.np = import_module("numpy")
        self.tokenizer = import_module("tokenizers").Tokenizer.from_str(
            assets["tokenizer.json"].decode()
        )
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            assets["model.onnx"],
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Return one finite raw logit per input in the original order."""
        if not query.strip():
            raise ValueError("Expected a query")
        np = self.np
        results: list[float] = []
        for start in range(0, len(documents), 8):
            pairs = [(query, text) for text in documents[start : start + 8]]
            tokens = self.tokenizer.encode_batch(pairs)
            inputs = {
                "input_ids": np.asarray([row.ids for row in tokens], dtype=np.int64),
                "attention_mask": np.asarray(
                    [row.attention_mask for row in tokens], dtype=np.int64
                ),
                "token_type_ids": np.asarray(
                    [row.type_ids for row in tokens], dtype=np.int64
                ),
            }
            (logits,) = self.session.run(["logits"], inputs)
            if logits.shape != (len(pairs), 1) or not np.isfinite(logits).all():
                raise ValueError("Invalid cross-encoder logits")
            results.extend(logits[:, 0].tolist())
        return results
