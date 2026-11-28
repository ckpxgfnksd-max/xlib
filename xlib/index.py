"""BM25 and embedding indexes over the post table.

Embeddings come from any OpenAI-compatible `/v1/embeddings` endpoint (config.py). Vectors are cached per
(model, text variant, post ID, text hash), so a daily rerun only embeds new or changed posts.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from xlib.config import Config

CACHE_FORMAT = "v2"
CJK_RE = re.compile(r"[㐀-鿿豈-﫿]+")
WORD_RE = re.compile(r"[a-z0-9_@#$%.+-]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = [w.strip(".-+") for w in WORD_RE.findall(text)]
    tokens = [t for t in tokens if t]
    for run in CJK_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def doc_text(post: dict, variant: str) -> str:
    """variant 'text': the post itself; 'text+note': the post plus Chase's notes on it."""
    body = post.get("text") or ""
    if variant == "text" and body:
        return f"@{post['author']}: {body}"
    notes = " / ".join(n["note"] for n in post["notes"] if n["kept"])
    return f"@{post['author']}: {body}\n{notes}".strip()


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg = float(self.lens.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(term)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                    out[i] += idf * f * (self.k1 + 1) / denom
        return out


class EmbeddingError(RuntimeError):
    pass


def format_query(cfg: Config, query: str) -> str:
    """Qwen3-embedding wants an instruction on queries only, not on documents."""
    flat = " ".join(query.split())
    return f"Instruct: {cfg.query_instruction}\nQuery:{flat}"[: cfg.max_chars]


def embed(cfg: Config, texts: list[str], retries: int = 4, query: bool = False) -> np.ndarray:
    """Embed texts in batches. Retries 409 (GPU held) and 503 with backoff, then raises EmbeddingError."""
    if cfg.offline:
        raise EmbeddingError("offline (XLIB_OFFLINE=1)")
    if query:
        texts = [format_query(cfg, t) for t in texts]
    try:
        key = cfg.api_key()
    except OSError:
        raise EmbeddingError("key file unreadable") from None
    out: list[list[float]] = []
    for start in range(0, len(texts), cfg.batch_size):
        batch = [t[: cfg.max_chars] for t in texts[start : start + cfg.batch_size]]
        body = json.dumps({"model": cfg.model, "input": batch}).encode()
        for attempt in range(retries + 1):
            req = urllib.request.Request(
                cfg.base_url.rstrip("/") + "/embeddings",
                data=body,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
                    data = json.load(resp)["data"]
                out.extend(d["embedding"] for d in sorted(data, key=lambda d: d["index"]))
                break
            except urllib.error.HTTPError as e:
                if e.code in (409, 429, 503) and attempt < retries:
                    time.sleep(min(30 * 2**attempt, 300))
                    continue
                raise EmbeddingError(f"embedding endpoint returned HTTP {e.code}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < retries:
                    time.sleep(min(30 * 2**attempt, 300))
                    continue
                raise EmbeddingError(f"embedding endpoint unreachable: {e}") from None
    vecs = np.asarray(out, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def vector_path(data_dir: Path, cfg: Config, variant: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", cfg.model)
    return data_dir / f"vectors.{safe}.{variant.replace('+', '_')}.npz"


def build_vectors(posts: list[dict], cfg: Config, data_dir: Path, variant: str) -> tuple[np.ndarray, int]:
    """Return vectors aligned with posts; embed only posts whose text is new or changed."""
    path = vector_path(data_dir, cfg, variant)
    cache: dict[str, np.ndarray] = {}
    if path.exists():
        z = np.load(path)
        cache = {k: v for k, v in zip(z["keys"].tolist(), z["vecs"])}
    texts = [doc_text(p, variant)[: cfg.max_chars] for p in posts]  # the text actually sent
    # The key covers the cache format and every input that shapes the vector, so no older cache can match.
    keys = [f"{p['id']}:{_hash(f'{CACHE_FORMAT}|{cfg.max_chars}|{t}')}" for p, t in zip(posts, texts)]
    missing = [i for i, k in enumerate(keys) if k not in cache]
    for start in range(0, len(missing), cfg.batch_size):
        chunk = missing[start : start + cfg.batch_size]
        for i, v in zip(chunk, embed(cfg, [texts[i] for i in chunk])):
            cache[keys[i]] = v
        # Save after every batch, so a run that fails later keeps what it already paid for.
        done = list(cache)
        np.savez(path, keys=np.array(done), vecs=np.stack([cache[k] for k in done]))
    if missing or len(cache) != len(set(keys)):
        np.savez(path, keys=np.array(keys), vecs=np.stack([cache[k] for k in keys]))  # drop stale entries
    return np.stack([cache[k] for k in keys]), len(missing)
