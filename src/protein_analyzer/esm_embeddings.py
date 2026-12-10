"""Per-protein ESM-2 embeddings with an on-disk cache.

Each sequence is run through a pretrained ESM-2 protein language model and the
last hidden layer is mean-pooled over the *real residues only*: padding tokens
and the BOS (<cls>) / EOS (<eos>) special tokens are masked out, so a protein's
vector does not depend on what else happened to be in its batch.

Embeddings are cached as ``embeddings.npy`` plus ``index.json``. The index is
keyed by the SHA-256 of the sequence (so an edited sequence never reuses a stale
vector) and stores the row in the array and the protein ID it was first seen as.
Each model gets its own cache sub-directory.

torch and transformers are imported lazily so the rest of the package works
without them installed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "facebook/esm2_t12_35M_UR50D"
# ESM-2 was trained on crops of at most 1022 residues (+ BOS/EOS = 1024 tokens).
MAX_RESIDUES = 1022


def sequence_hash(sequence: str) -> str:
    """Stable cache key for a sequence."""
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


class EmbeddingCache:
    """Append-only store of embeddings keyed by sequence hash."""

    def __init__(self, cache_dir: str | Path, model_name: str = DEFAULT_MODEL):
        self.dir = Path(cache_dir) / model_name.replace("/", "__")
        self.array_path = self.dir / "embeddings.npy"
        self.index_path = self.dir / "index.json"
        self.model_name = model_name
        self.index: Dict[str, Dict[str, object]] = {}
        self.array: Optional[np.ndarray] = None
        if self.index_path.exists() and self.array_path.exists():
            meta = json.loads(self.index_path.read_text())
            self.index = meta["entries"]
            self.array = np.load(self.array_path)
            if len(self.index) != self.array.shape[0]:
                logger.warning("Embedding cache index/array mismatch; rebuilding cache")
                self.index, self.array = {}, None

    def get(self, sequence: str) -> Optional[np.ndarray]:
        entry = self.index.get(sequence_hash(sequence))
        if entry is None or self.array is None:
            return None
        return self.array[int(entry["row"])]

    def add(self, ids: Sequence[str], sequences: Sequence[str], vectors: np.ndarray) -> None:
        start = 0 if self.array is None else self.array.shape[0]
        for offset, (pid, seq) in enumerate(zip(ids, sequences)):
            self.index[sequence_hash(seq)] = {"row": start + offset, "id": pid}
        vectors = vectors.astype(np.float32)
        self.array = vectors if self.array is None else np.vstack([self.array, vectors])

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.array_path, self.array)
        self.index_path.write_text(json.dumps(
            {"model": self.model_name, "key": "sha256(sequence)", "entries": self.index},
            indent=1,
        ))


def _load_model(model_name: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
    model.eval()
    return tokenizer, model


def residue_mask(attention_mask):
    """Attention mask with BOS and EOS also zeroed: 1 only on real residues."""
    import torch

    mask = attention_mask.clone()
    mask[:, 0] = 0  # BOS / <cls>
    eos_pos = attention_mask.sum(dim=1) - 1  # last non-padding token is <eos>
    mask[torch.arange(mask.shape[0]), eos_pos] = 0
    return mask


def _embed_batch(tokenizer, model, sequences: List[str]) -> np.ndarray:
    import torch

    batch = tokenizer(
        sequences, return_tensors="pt", padding=True,
        truncation=True, max_length=MAX_RESIDUES + 2,
    )
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state  # (B, T, D)
    mask = residue_mask(batch["attention_mask"]).unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return pooled.cpu().numpy()


def embed_sequences(
    ids: Sequence[str],
    sequences: Sequence[str],
    cache_dir: str | Path = ".cache/esm",
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 8,
) -> np.ndarray:
    """Return an ``(n, hidden_dim)`` array of mean-pooled ESM-2 embeddings.

    Sequences already in the cache are not recomputed. New ones are embedded in
    length-sorted batches (less padding, faster on CPU) and appended to the cache.
    """
    sequences = [s.upper() for s in sequences]
    cache = EmbeddingCache(cache_dir, model_name)

    todo = [i for i, s in enumerate(sequences) if cache.get(s) is None]
    # identical sequences under different IDs only need one forward pass
    seen, unique_todo = set(), []
    for i in todo:
        if sequences[i] not in seen:
            seen.add(sequences[i])
            unique_todo.append(i)

    logger.info("ESM-2 embeddings: %d cached, %d to compute (%s)",
                len(sequences) - len(todo), len(unique_todo), model_name)

    if unique_todo:
        n_trunc = sum(len(sequences[i]) > MAX_RESIDUES for i in unique_todo)
        if n_trunc:
            logger.info("%d sequences longer than %d aa are truncated", n_trunc, MAX_RESIDUES)
        tokenizer, model = _load_model(model_name)
        order = sorted(unique_todo, key=lambda i: len(sequences[i]))
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            vecs = _embed_batch(tokenizer, model, [sequences[i] for i in idx])
            cache.add([ids[i] for i in idx], [sequences[i] for i in idx], vecs)
            if (b // batch_size) % 25 == 0:
                logger.info("  embedded %d / %d", min(b + batch_size, len(order)), len(order))
        cache.save()

    return np.stack([cache.get(s) for s in sequences])
