"""Rank kept posts for a query and render the visible hit block."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from xlib.config import Config
from xlib.index import BM25, EmbeddingError, build_vectors, doc_text, embed, vector_path

RRF_K = 60


@dataclass
class Hit:
    post: dict
    score: float
    cosine: float | None
    bm25: float


class Searcher:
    def __init__(self, posts: list[dict], cfg: Config, variant: str = "text+note"):
        self.posts = [p for p in posts if p["kept"]]
        self.cfg, self.variant = cfg, variant
        self.bm25 = BM25([doc_text(p, variant) for p in self.posts])
        self.vecs: np.ndarray | None = None
        if vector_path(cfg.data_dir, cfg, variant).exists():
            try:
                self.vecs, _ = build_vectors(self.posts, cfg, cfg.data_dir, variant)
            except EmbeddingError:
                self.vecs = None

    def rank(
        self, query: str, mode: str = "hybrid", age_boost: float = 0.0, qvec: np.ndarray | None = None
    ) -> list[Hit]:
        bm = self.bm25.scores(query)
        cos = None
        if mode in ("hybrid", "embed") and self.vecs is not None:
            try:
                if qvec is None:
                    qvec = embed(self.cfg, [query], retries=1, query=True)[0]
                cos = self.vecs @ qvec
            except EmbeddingError:
                cos = None
        if mode == "embed" and cos is None:
            raise EmbeddingError("embedding unavailable for mode=embed")
        if mode == "bm25" or cos is None:
            score = bm.copy()
        elif mode == "embed":
            score = cos.astype(float)
        else:
            score = _rrf(bm) + _rrf(cos)
        if age_boost:
            score = score * (1 + age_boost * self._age_frac())
        order = np.argsort(-score, kind="stable")
        return [
            Hit(self.posts[i], float(score[i]), None if cos is None else float(cos[i]), float(bm[i]))
            for i in order
        ]

    def _age_frac(self) -> np.ndarray:
        days = np.array([_days(p["first_seen"]) for p in self.posts], dtype=float)
        span = days.max() - days.min() or 1.0
        return (days - days.min()) / span


def _rrf(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores))
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return 1.0 / (RRF_K + ranks)


def _days(d: str | None) -> int:
    """Days before today; older posts get a larger number."""
    if not d:
        return 0
    return (date.today() - date.fromisoformat(d)).days


def relevant(hits: list[Hit], top: int, min_cosine: float, min_bm25: float) -> list[Hit]:
    """Keep the top hits that pass the calibrated floor (cosine when present, else BM25)."""
    out = []
    for h in hits[:top]:
        ok = h.cosine >= min_cosine if h.cosine is not None else h.bm25 >= min_bm25
        if ok:
            out.append(h)
    return out


def _note(post: dict) -> str:
    kept = [n for n in post["notes"] if n["kept"] and n["note"]]
    if not kept:
        return ""
    n = min(kept, key=lambda n: n["date"] or "")
    return n["note"]


# How the reader should use the hits: answer first, then list them. Blind A/B in EVALS.md: hits used inside the
# answer scored worse than no library on held-out questions; answer-first with a separate list did not.
FOOTER = "先不看这些帖子，独立写完回答，正文不引用它们；答完后另起一节「X 库里相关的」，每条一行：[Xn] @作者：这条帖子和回答的哪一点有关、补充了什么；标注看不出内容或不相关的不列，都不列就写「无」。"


def render(hits: list[Hit], total: int, mode: str) -> str:
    if not hits:
        return f"X 库 · 无相关（{mode}，{total} 条中没有过阈值的帖子）"
    lines = [f"X 库 · 命中 {len(hits)} 条（{mode}，{total} 条中）"]
    for i, h in enumerate(hits, 1):
        p = h.post
        tags = "/".join(p["q_tags"]) or "-"
        note = _note(p)
        if len(note) > 160:
            note = note[:157] + "..."
        lines.append(f"[X{i}] @{p['author']} · 收于 {p['first_seen']} · {tags} · {p['url']}")
        if note:
            lines.append(f"     当初的标注：{note}")
    lines.append(FOOTER)
    return "\n".join(lines)


def load_posts(data_dir: Path) -> list[dict]:
    from xlib.ingest import read_jsonl

    return read_jsonl(data_dir / "posts.jsonl")
