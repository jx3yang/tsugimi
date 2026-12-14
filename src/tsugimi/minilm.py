"""Pinned MiniLM CPU encoder. Runtime initialization uses local files only."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "model.onnx": (
        "onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
}


def verify(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Invalid checksum for {path.name}")
    return data


class MiniLM:
    def __init__(self, root: Path):
        assets = {
            name: verify(root / name, digest) for name, (_, digest) in FILES.items()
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

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        np = self.np
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.asarray([row.attention_mask for row in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([row.ids for row in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(mask),
        }
        (hidden,) = self.session.run(["last_hidden_state"], inputs)
        weights = mask[:, :, None].astype(np.float32)
        # DenseRetriever performs L2 normalization after masked mean pooling.
        return ((hidden * weights).sum(axis=1) / weights.sum(axis=1)).tolist()

    encode_queries = encode_documents
