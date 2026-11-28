"""Retrieval evaluation.

Two query sets, both built from the archive itself so nobody hand-picks the answers:

- themes: each recurring theme in a weekly review is a query. Relevant posts are kept posts by an @author
  the theme names, first seen inside that review's week. Split 70/30 by a fixed hash into dev and held-out.
- notes: each kept post's earliest note (Chase's own one-line summary, usually Chinese for an English post)
  is a query whose one relevant post is that post. Scored only on the 'text' variant, which leaves notes
  out of the index, so the answer text is not in the document.

Irrelevant queries (eval/irrelevant.txt) calibrate the floor below which `search` prints 无相关.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from xlib.ingest import split_bundle

THEME_HEAD = "#### 1. 反复出现的主题"
THEME_ITEM_RE = re.compile(r"^\d+\.\s+\*\*(.+?)\*\*(.*)$")
HANDLE_RE = re.compile(r"@([A-Za-z0-9_]{2,})")
REVIEW_PATH_RE = re.compile(r"intel/reviews/(\d{4}-\d{2}-\d{2})-weekly-dreaming-review\.md$")


def theme_queries(files: list[tuple[str, list[str]]], posts: list[dict]) -> list[dict]:
    kept = [p for p in posts if p["kept"]]
    out = []
    for path, lines in files:
        m = REVIEW_PATH_RE.search(path)
        if not m:
            continue
        end = date.fromisoformat(m.group(1))
        start = end - timedelta(days=8)
        in_themes = False
        for line in lines:
            if line.startswith("#### "):
                in_themes = line.startswith(THEME_HEAD)
                continue
            item = THEME_ITEM_RE.match(line.strip()) if in_themes else None
            if not item:
                continue
            title, body = item.group(1), item.group(2)
            handles = {h.lower() for h in HANDLE_RE.findall(body)}
            if "grapeot" in body.lower():
                handles.add("grapeot")
            rel = [
                p["id"]
                for p in kept
                if p["author"].lower() in handles
                and p["first_seen"]
                and start <= date.fromisoformat(p["first_seen"]) <= end
            ]
            if rel:
                out.append({"query": title, "relevant": sorted(rel), "source": path})
    for q in out:
        h = int(hashlib.sha256(q["query"].encode()).hexdigest(), 16)
        q["split"] = "heldout" if h % 10 < 3 else "dev"
    return out


def note_queries(posts: list[dict]) -> list[dict]:
    out = []
    for p in posts:
        if not p["kept"] or not p.get("text"):
            continue
        notes = sorted((n for n in p["notes"] if n["kept"] and len(n["note"]) >= 12), key=lambda n: n["date"] or "")
        if notes:
            q = re.sub(rf"@{re.escape(p['author'])}\b", "", notes[0]["note"], flags=re.IGNORECASE).strip()
            out.append({"query": q, "relevant": [p["id"]]})
    return out


def metrics(ranked_ids: list[str], relevant: list[str], k: int = 10) -> dict:
    rel = set(relevant)
    top = ranked_ids[:k]
    hits = [1 if i in rel else 0 for i in top]
    dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
    idcg = sum(1 / math.log2(r + 2) for r in range(min(len(rel), k)))
    rr = next((1 / (r + 1) for r, i in enumerate(ranked_ids) if i in rel), 0.0)
    return {"recall": sum(hits) / len(rel), "ndcg": dcg / idcg if idcg else 0.0, "mrr": rr}


def mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 7) -> tuple[float, float]:
    """95% interval of the mean; the noise band for comparing configurations."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    means = arr[rng.integers(0, len(arr), (n, len(arr)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_review_files(bundle: Path) -> list[tuple[str, list[str]]]:
    if bundle.is_dir():
        from xlib.ingest import read_intel_dir

        return read_intel_dir(bundle)
    return split_bundle(bundle.read_text(encoding="utf-8"))


def write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
