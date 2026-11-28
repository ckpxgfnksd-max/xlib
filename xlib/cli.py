"""xlib: search Chase's curated X posts.

    xlib ingest <bundle.md | intel/>     build data/posts.jsonl
    xlib embed                           embed new or changed posts (both text variants)
    xlib search "<question>" [--top 5] [--mode hybrid|bm25|embed] [--json]
    xlib eval <bundle.md | intel/>       compare configurations, write data/eval_report.json and thresholds

Exit codes for search: 0 hits printed, 1 ran and found nothing relevant, 2 could not run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from xlib.config import load_config
from xlib.index import EmbeddingError, build_vectors, embed
from xlib.ingest import load, write_jsonl
from xlib.search import Searcher, load_posts, relevant, render

VARIANTS = ("text", "text+note")


def _thresholds(data_dir: Path) -> dict:
    path = data_dir / "thresholds.json"
    if path.exists():
        return json.loads(path.read_text())
    # Uncalibrated: embedding as in EVALS.md, and a BM25 floor above zero so unmatched posts never show.
    return {"min_cosine": 0.45, "min_bm25": 5.0, "mode": "embed", "variant": "text+note", "age_boost": 0.0}


def cmd_ingest(args, cfg) -> int:
    posts = load(Path(args.source))
    write_jsonl(posts, cfg.data_dir / "posts.jsonl")
    kept = [p for p in posts.values() if p.kept]
    missing = [p.url for p in kept if not p.text]
    print(f"posts {len(posts)} · kept {len(kept)} · kept without full text {len(missing)}")
    (cfg.data_dir / "missing_text.txt").write_text("\n".join(missing) + "\n")
    return 0


def cmd_embed(args, cfg) -> int:
    posts = [p for p in load_posts(cfg.data_dir) if p["kept"]]
    try:
        for v in VARIANTS:
            _, n = build_vectors(posts, cfg, cfg.data_dir, v)
            print(f"{v}: embedded {n} new, {len(posts)} total")
    except EmbeddingError as e:
        print(f"xlib embed: {e}; vectors already cached are kept, rerun later", file=sys.stderr)
        return 2
    return 0


def cmd_search(args, cfg) -> int:
    th = _thresholds(cfg.data_dir)
    try:
        s = Searcher(load_posts(cfg.data_dir), cfg, th["variant"])
    except FileNotFoundError:
        print("xlib search: no data/posts.jsonl; run xlib ingest first", file=sys.stderr)
        return 2
    mode = args.mode or th["mode"]
    try:
        hits = s.rank(args.query, mode, th.get("age_boost", 0.0))
    except EmbeddingError as e:
        print(f"xlib search: embedding unavailable ({e}); using bm25", file=sys.stderr)
        hits = s.rank(args.query, "bm25")
    used = mode if hits and (hits[0].cosine is not None or mode == "bm25") else "bm25"
    keep = relevant(hits, args.top, th["min_cosine"], th["min_bm25"])
    if args.json:
        print(json.dumps([{**h.post, "score": h.score, "cosine": h.cosine} for h in keep], ensure_ascii=False))
    else:
        print(render(keep, len(s.posts), used))
    return 0 if keep else 1


def cmd_eval(args, cfg) -> int:
    from xlib import evaluate as ev

    posts = load_posts(cfg.data_dir)
    files = ev.load_review_files(Path(args.source))
    themes = ev.theme_queries(files, posts)
    notes = ev.note_queries(posts)
    irrelevant = [l.strip() for l in Path(args.irrelevant).read_text().splitlines() if l.strip()]
    ev.write(cfg.data_dir / "eval_themes.json", themes)

    report: dict = {"counts": {"themes": len(themes), "notes": len(notes), "irrelevant": len(irrelevant)}}
    qvec_cache: dict[str, np.ndarray] = {}
    all_q = [q["query"] for q in themes + notes] + irrelevant
    try:
        vecs = embed(cfg, all_q, query=True)
        qvec_cache = dict(zip(all_q, vecs))
        modes = ("bm25", "embed", "hybrid")
    except EmbeddingError as e:
        print(f"embedding unavailable ({e}); evaluating bm25 only", file=sys.stderr)
        modes = ("bm25",)

    configs = []
    for variant in VARIANTS:
        s = Searcher(posts, cfg, variant)
        for mode in modes:
            if mode != "bm25" and s.vecs is None:
                continue
            for boost in (0.0, 0.1) if mode == "hybrid" else (0.0,):
                name = f"{mode}/{variant}/age{boost}"
                row: dict = {"name": name, "mode": mode, "variant": variant, "age_boost": boost}
                for split in ("dev", "heldout"):
                    qs = [q for q in themes if q["split"] == split]
                    m = [
                        ev.metrics([h.post["id"] for h in s.rank(q["query"], mode, boost, qvec_cache.get(q["query"]))], q["relevant"])
                        for q in qs
                    ]
                    row[split] = ev.mean(m)
                    row[split + "_ndcg_ci"] = ev.bootstrap_ci([x["ndcg"] for x in m])
                if variant == "text":
                    m = [
                        ev.metrics([h.post["id"] for h in s.rank(q["query"], mode, boost, qvec_cache.get(q["query"]))], q["relevant"])
                        for q in notes
                    ]
                    row["notes"] = ev.mean(m)
                    row["notes_mrr_ci"] = ev.bootstrap_ci([x["mrr"] for x in m])
                top_irr = [s.rank(q, mode, boost, qvec_cache.get(q))[0] for q in irrelevant]
                row["irrelevant_top_cosine"] = [h.cosine for h in top_irr]
                row["irrelevant_top_bm25"] = [h.bm25 for h in top_irr]
                configs.append(row)
                print(f"{name:28s} dev nDCG {row['dev'].get('ndcg', 0):.3f}  heldout nDCG {row['heldout'].get('ndcg', 0):.3f}"
                      + (f"  notes MRR {row['notes']['mrr']:.3f}" if "notes" in row else ""))
    report["configs"] = configs
    best = max(configs, key=lambda r: r["dev"].get("ndcg", 0))
    if args.pick:
        best = next(r for r in configs if r["name"] == args.pick)
    report["chosen_on_dev"] = best["name"]
    # Floor: the highest top-1 score any irrelevant query reached. Report how many real queries clear it.
    cos_floor = max((c for c in best["irrelevant_top_cosine"] if c is not None), default=0.0)
    bm_floor = max(best["irrelevant_top_bm25"], default=0.0)
    th = {"mode": best["mode"], "variant": best["variant"], "age_boost": best["age_boost"],
          "min_cosine": round(cos_floor + 0.005, 4), "min_bm25": round(bm_floor + 0.01, 3)}
    s = Searcher(posts, cfg, th["variant"])
    passing = []
    for q in themes:
        top = s.rank(q["query"], th["mode"], th["age_boost"], qvec_cache.get(q["query"]))[0]
        passing.append(bool(relevant([top], 1, th["min_cosine"], th["min_bm25"])))
    th["theme_queries_clearing_floor"] = f"{sum(passing)}/{len(passing)}"
    report["thresholds"] = th
    ev.write(cfg.data_dir / "thresholds.json", th)
    ev.write(cfg.data_dir / "eval_report.json", report)
    print(f"floor: {th}")
    print(f"chosen: {best['name']} (heldout nDCG {best['heldout'].get('ndcg', 0):.3f}, CI {best['heldout_ndcg_ci']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="xlib", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest"); p.add_argument("source")
    sub.add_parser("embed")
    p = sub.add_parser("search"); p.add_argument("query", nargs="?"); p.add_argument("--top", type=int, default=5)
    p.add_argument("--b64", help="query as base64 UTF-8 (used over ssh so shell characters cannot interfere)")
    p.add_argument("--mode", choices=("hybrid", "bm25", "embed")); p.add_argument("--json", action="store_true")
    p = sub.add_parser("eval"); p.add_argument("source")
    p.add_argument("--pick", help="configuration to write thresholds for, e.g. embed/text+note/age0.0")
    p.add_argument("--irrelevant", default=str(Path(__file__).resolve().parent.parent / "eval/irrelevant.txt"))
    args = ap.parse_args(argv)
    if args.cmd == "search":
        if args.b64:
            import base64

            args.query = base64.b64decode(args.b64).decode("utf-8")
        if not args.query:
            ap.error("search needs a query or --b64")
    cfg = load_config()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return {"ingest": cmd_ingest, "embed": cmd_embed, "search": cmd_search, "eval": cmd_eval}[args.cmd](args, cfg)
