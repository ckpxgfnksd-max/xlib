"""Tests on a synthetic archive. No real posts or notes live in this repo."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["XLIB_OFFLINE"] = "1"

from xlib.config import Config  # noqa: E402
from xlib.evaluate import metrics, note_queries, theme_queries  # noqa: E402
from xlib.index import tokenize  # noqa: E402
from xlib.ingest import ingest, split_bundle, write_jsonl, read_jsonl  # noqa: E402
from xlib.search import Searcher, relevant, render  # noqa: E402

BUNDLE = """# bundle

## intel/digests/2026-11-20-12q.md

### digest

#### 匹配（2 条，已收藏，见文末状态）
- [@alice 验证是瓶颈](https://x.com/alice/status/100) — Q9/Q4：审代码比写代码慢，agent 写得快但验收跟不上。
- [@bob sourdough](https://x.com/bob/status/200) — Q5：面包发酵的温度曲线。

#### 你可能想静音的账号
- @spam → 3（https://x.com/spam/status/300，提示词钩子）

#### 原文全文

###### @alice · 100 · 2026-11-19T10:00:00.000Z (UTC)
[原帖链接](https://x.com/i/status/100)

> Review is now the bottleneck: agents write code faster than we can verify it.

###### 原帖 200
> Bread proofing at 26C for four hours.

## intel/grapeot/2026-11-21-note.md

#### 1. 标题（400）
链接：https://x.com/grapeot/status/400
- 论点：外部审计和熔断要分开验收。

## intel/reviews/2026-11-21-weekly-dreaming-review.md

#### 1. 反复出现的主题（跨多天）

1. **瓶颈从写代码移到验证**（Q9）— 11/20 @alice「审代码慢」。
"""


def build():
    files = split_bundle(BUNDLE)
    return files, ingest(files)


def test_ingest_kept_and_fulltext():
    _, posts = build()
    assert set(posts) == {"100", "200", "300", "400"}
    assert posts["100"].kept and posts["100"].text.startswith("Review is now")
    assert posts["200"].author == "bob" and posts["200"].text.startswith("Bread")
    assert not posts["300"].kept, "mute-list links are not selections"
    assert posts["400"].kept and posts["400"].first_seen == "2026-11-21"


def test_jsonl_roundtrip_is_deterministic(tmp_path):
    _, posts = build()
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(posts, a)
    write_jsonl(build()[1], b)
    assert a.read_bytes() == b.read_bytes()
    rows = read_jsonl(a)
    assert rows[0]["q_tags"] == ["Q4", "Q9"]


def test_tokenize_mixes_cjk_bigrams_and_words():
    assert tokenize("Agent 验证瓶颈") == ["agent", "验证", "证瓶", "瓶颈"]


def test_bm25_search_and_render(tmp_path):
    _, posts = build()
    write_jsonl(posts, tmp_path / "posts.jsonl")
    rows = read_jsonl(tmp_path / "posts.jsonl")
    s = Searcher(rows, Config(data_dir=tmp_path, offline=True))
    hits = s.rank("验证 瓶颈", "hybrid")
    assert hits[0].post["id"] == "100" and hits[0].cosine is None
    out = render(relevant(hits, 3, 0.0, 0.5), len(s.posts), "bm25")
    assert out.startswith("X 库 · 命中") and "[X1] @alice" in out and "当初的标注" in out
    assert render([], 3, "bm25").startswith("X 库 · 无相关")


def test_eval_sets_and_metrics():
    files, posts = build()
    rows = [p.to_json() for p in posts.values()]
    themes = theme_queries(files, rows)
    assert themes and themes[0]["relevant"] == ["100"]
    assert {q["relevant"][0] for q in note_queries(rows)} == {"100", "200"}
    m = metrics(["9", "100"], ["100"])
    assert m["recall"] == 1.0 and m["mrr"] == 0.5


def test_key_file_skips_comments(tmp_path):
    kf = tmp_path / "k.keys"
    kf.write_text("# comment\n\nsecret-1\nsecret-2\n")
    os.environ.pop("XLIB_API_KEY", None)
    assert Config(key_file=str(kf)).api_key() == "secret-1"


def test_query_format_has_instruction_and_flat_text():
    from xlib.index import format_query

    q = format_query(Config(query_instruction="find posts"), "a\n b  c")
    assert q == "Instruct: find posts\nQuery:a b c"


def test_search_b64_decodes(tmp_path, capsys):
    import base64
    from xlib.cli import main

    _, posts = build()
    write_jsonl(posts, tmp_path / "posts.jsonl")
    os.environ["XLIB_DATA_DIR"] = str(tmp_path)
    try:
        code = main(["search", "--b64", base64.b64encode("验证 瓶颈".encode()).decode(), "--mode", "bm25"])
    finally:
        os.environ.pop("XLIB_DATA_DIR")
    assert code == 0 and "[X1] @alice" in capsys.readouterr().out
