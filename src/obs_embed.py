"""Dense question and passage embeddings for the point-1 controller.

The published policy still reads the 25-d vector. This module is used only
when ``policy.learned.dense_obs`` is true. MiniLM is 384-d. The question
vector and the mean of the current top passages are appended after the 25
numbers, so ``legal_mask`` still reads the same indices.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384

_encoder: Callable[[list[str]], np.ndarray] | None = None
_cache: dict[str, np.ndarray] = {}
_model = None
_tokenizer = None
_device = None


def set_encoder_for_tests(fn: Callable[[list[str]], np.ndarray] | None) -> None:
    """Replace the encoder. Tests pass a stub so they do not download MiniLM."""
    global _encoder
    _encoder = fn
    _cache.clear()


def _load_minilm():
    global _model, _tokenizer, _device
    if _model is not None:
        return
    import torch
    from transformers import AutoModel, AutoTokenizer

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    _model = AutoModel.from_pretrained(EMBED_MODEL)
    _model.to(_device)
    _model.eval()


def _mean_pool(last_hidden, mask):
    import torch

    weights = mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = (last_hidden * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def _encode_minilm(texts: list[str]) -> np.ndarray:
    import torch

    _load_minilm()
    assert _tokenizer is not None and _model is not None and _device is not None
    cleaned = [text if str(text).strip() else " " for text in texts]
    encoded = _tokenizer(
        cleaned,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    encoded = {k: v.to(_device) for k, v in encoded.items()}
    with torch.no_grad():
        out = _model(**encoded)
        pooled = _mean_pool(out.last_hidden_state, encoded["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return pooled.detach().cpu().numpy().astype(np.float32)


def encode_texts(texts: list[str]) -> np.ndarray:
    """Return one L2-normalized row per text. Cached by the exact string."""
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    missing = [text for text in texts if text not in _cache]
    if missing:
        encoder = _encoder or _encode_minilm
        vecs = np.asarray(encoder(missing), dtype=np.float32)
        if vecs.shape != (len(missing), EMBED_DIM):
            raise ValueError(f"encoder returned {vecs.shape}, expected {(len(missing), EMBED_DIM)}")
        for text, vec in zip(missing, vecs):
            _cache[text] = vec
    return np.stack([_cache[text] for text in texts], axis=0)


def dense_channels(obs: dict[str, Any]) -> np.ndarray:
    """Question embedding, then mean of the current top passages.

    Before retrieval the passage half is zeros. The question half is always
    the original question, not a rewrite.
    """
    question = str(obs.get("query") or "")
    q_vec = encode_texts([question])[0]
    passages = [str(p) for p in (obs.get("passage_texts") or []) if str(p).strip()]
    if passages:
        p_vec = encode_texts(passages).mean(axis=0)
    else:
        p_vec = np.zeros(EMBED_DIM, dtype=np.float32)
    return np.concatenate([q_vec, p_vec]).astype(np.float32)
