"""Score query/passage pairs with bge-reranker-v2-m3 on MLX (Apple Silicon).

    pip install mlx tokenizers huggingface_hub
    python rerank.py "what is panda?" "hi" "The giant panda is a bear species endemic to China."

A self-contained XLM-RoBERTa cross-encoder in MLX. It loads this repository's
8-bit checkpoint (or BAAI's original float32 one: the tensor names are the same,
only the 8-bit layers carry `.scales` and `.biases`). Scores are raw logits;
apply a sigmoid for a 0..1 relevance.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def __call__(self, x, mask):
        b, n, d = x.shape
        split = lambda t: t.reshape(b, n, self.heads, -1).transpose(0, 2, 1, 3)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // self.heads) ** -0.5, mask=mask)
        return out.transpose(0, 2, 1, 3).reshape(b, n, d)


class Output(nn.Module):
    def __init__(self, inner: int, dim: int, eps: float):
        super().__init__()
        self.dense = nn.Linear(inner, dim)
        self.LayerNorm = nn.LayerNorm(dim, eps=eps)

    def __call__(self, x, residual):
        return self.LayerNorm(self.dense(x) + residual)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float):
        super().__init__()
        self.self = SelfAttention(dim, heads)
        self.output = Output(dim, dim, eps)

    def __call__(self, x, mask):
        return self.output(self.self(x, mask), x)


class Intermediate(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.dense = nn.Linear(dim, inner)

    def __call__(self, x):
        return nn.gelu(self.dense(x))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        eps = c["layer_norm_eps"]
        self.attention = Attention(c["hidden_size"], c["num_attention_heads"], eps)
        self.intermediate = Intermediate(c["hidden_size"], c["intermediate_size"])
        self.output = Output(c["intermediate_size"], c["hidden_size"], eps)

    def __call__(self, x, mask):
        x = self.attention(x, mask)
        return self.output(self.intermediate(x), x)


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layer = [Layer(c) for _ in range(c["num_hidden_layers"])]


class Embeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.word_embeddings = nn.Embedding(c["vocab_size"], d)
        self.position_embeddings = nn.Embedding(c["max_position_embeddings"], d)
        self.token_type_embeddings = nn.Embedding(c["type_vocab_size"], d)
        self.LayerNorm = nn.LayerNorm(d, eps=c["layer_norm_eps"])


class Roberta(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = Embeddings(c)
        self.encoder = Encoder(c)


class Classifier(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dense = nn.Linear(c["hidden_size"], c["hidden_size"])
        self.out_proj = nn.Linear(c["hidden_size"], 1)


class Reranker(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pad = c["pad_token_id"]
        self.roberta = Roberta(c)
        self.classifier = Classifier(c)

    def __call__(self, ids, attention):
        e = self.roberta.embeddings
        # XLM-R positions: padding_idx + 1 + index for real tokens, padding_idx for padding.
        positions = (mx.cumsum(attention, axis=1) * attention + self.pad).astype(mx.int32)
        x = e.word_embeddings(ids) + e.position_embeddings(positions) + e.token_type_embeddings(mx.zeros_like(ids))
        x = e.LayerNorm(x)
        mask = mx.where(attention[:, None, None, :] > 0, 0.0, -1e9).astype(x.dtype)
        for layer in self.roberta.encoder.layer:
            x = layer(x, mask)
        h = mx.tanh(self.classifier.dense(x[:, 0]))
        return self.classifier.out_proj(h)[:, 0]


def load(path: str | Path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    weights = mx.load(str(path / "model.safetensors"))
    model = Reranker(config)
    if "quantization" in config:
        q = config["quantization"]
        nn.quantize(model, group_size=q["group_size"], bits=q["bits"],
                    class_predicate=lambda p, m: f"{p}.scales" in weights)
    model.load_weights(list(weights.items()))
    model.eval()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    # bge-reranker-v2-m3 admite 8192; con 512 se cortaba el 73 % de las píldoras (el dato quedaba fuera)
    tokenizer.enable_truncation(int(os.environ.get("RERANK_MAX_TOKENS", "2048")))
    return model, tokenizer


def score(model, tokenizer, query: str, passages: list[str]) -> list[float]:
    encodings = tokenizer.encode_batch([(query, p) for p in passages])
    n = max(len(e.ids) for e in encodings)
    ids = mx.array([e.ids + [1] * (n - len(e.ids)) for e in encodings])
    attention = mx.array([[1] * len(e.ids) + [0] * (n - len(e.ids)) for e in encodings])
    return model(ids, attention).astype(mx.float32).tolist()


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    model, tokenizer = load(snapshot_download("nikioth/bge-reranker-v2-m3-mlx-8bit"))
    query, passages = sys.argv[1], sys.argv[2:]
    for s, p in sorted(zip(score(model, tokenizer, query, passages), passages), reverse=True):
        print(f"{s:8.3f}  {p}")
