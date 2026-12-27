"""Put the most useful chunks first, with a small model that runs inside this app.

Vector search compares two separate summaries (the question's and the chunk's).
This model reads the question and the chunk together, so it judges better but is
slower. That is why it only sees the best candidates, never the whole library.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Padding, Tokenizer, Truncation

FOLDER = Path(__file__).parent / "reranker"
MAX_TOKENS = 512  # the most this model can read at once


@lru_cache
def _load():
    tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json")).compile()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(
        str(FOLDER / "model.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def rerank(question: str, chunks: list[dict]) -> list[dict]:
    if not chunks:
        return []
    tokenizer, session = _load()
    pairs = tokenizer.encode_batch(
        [(question, chunk["text"]) for chunk in chunks],
        padding=Padding(), truncation=Truncation(MAX_TOKENS, strategy="only_second"),
    )
    scores = session.run(None, {
        "input_ids": np.array([p.ids for p in pairs], dtype=np.int64),
        "attention_mask": np.array([p.attention_mask for p in pairs], dtype=np.int64),
        "token_type_ids": np.array([p.type_ids for p in pairs], dtype=np.int64),
    })[0][:, 0]
    return [chunks[i] for i in np.argsort(-scores, kind="stable")]
