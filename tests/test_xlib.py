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
from xlib.search import FOOTER, Searcher, relevant, render  # noqa: E402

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
    # Hits come with the answer-first instruction as the last line; the empty block carries none.
    assert out.splitlines()[-1] == FOOTER and "「X 库里相关的」" in FOOTER and "正文不引用" in FOOTER
    assert FOOTER not in render([], 3, "bm25")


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
    (tmp_path / "thresholds.json").write_text(
        '{"mode": "bm25", "variant": "text+note", "age_boost": 0.0, "min_cosine": 0.4, "min_bm25": 0.5}')
    os.environ["XLIB_DATA_DIR"] = str(tmp_path)
    try:
        code = main(["search", "--b64", base64.b64encode("验证 瓶颈".encode()).decode(), "--mode", "bm25"])
    finally:
        os.environ.pop("XLIB_DATA_DIR")
    assert code == 0 and "[X1] @alice" in capsys.readouterr().out


def _rows():
    return [p.to_json() for p in build()[1].values() if p.kept]


def test_embed_progress_survives_a_failed_later_batch(tmp_path, monkeypatch):
    import numpy as np
    from xlib import index

    calls = []

    def fake_embed(cfg, texts, **kw):
        calls.append(len(texts))
        if len(calls) == 2:
            raise index.EmbeddingError("HTTP 503")
        return np.ones((len(texts), 3), dtype=np.float32)

    monkeypatch.setattr(index, "embed", fake_embed)
    cfg = Config(data_dir=tmp_path, batch_size=2)
    rows = _rows()
    try:
        index.build_vectors(rows, cfg, tmp_path, "text")
    except index.EmbeddingError:
        pass
    calls.clear()
    monkeypatch.setattr(index, "embed", lambda cfg, texts, **kw: (calls.append(len(texts)), np.ones((len(texts), 3), dtype=np.float32))[1])
    _, n = index.build_vectors(rows, cfg, tmp_path, "text")
    assert n == len(rows) - 2 and calls == [len(rows) - 2], "the first batch was not re-sent"


def test_cache_key_follows_truncation(tmp_path, monkeypatch):
    import numpy as np
    from xlib import index

    monkeypatch.setattr(index, "embed", lambda cfg, texts, **kw: np.ones((len(texts), 3), dtype=np.float32))
    rows = _rows()
    index.build_vectors(rows, Config(data_dir=tmp_path, max_chars=4), tmp_path, "text")
    _, n = index.build_vectors(rows, Config(data_dir=tmp_path, max_chars=100), tmp_path, "text")
    assert n == len(rows)


def test_search_falls_back_to_bm25_when_embed_mode_fails(tmp_path, capsys):
    import json as _json
    from xlib.cli import main

    _, posts = build()
    write_jsonl(posts, tmp_path / "posts.jsonl")
    (tmp_path / "thresholds.json").write_text(_json.dumps(
        {"mode": "embed", "variant": "text+note", "age_boost": 0.0, "min_cosine": 0.4, "min_bm25": 0.5}))
    os.environ["XLIB_DATA_DIR"] = str(tmp_path)
    try:
        code = main(["search", "验证 瓶颈"])
    finally:
        os.environ.pop("XLIB_DATA_DIR")
    out = capsys.readouterr().out
    assert code == 0 and out.startswith("X 库 · 命中") and "bm25" in out.splitlines()[0]


def test_deploy_stops_before_sending_when_posts_missing(tmp_path):
    import subprocess

    fake = tmp_path / "bin"
    fake.mkdir()
    log = tmp_path / "ssh.log"
    (fake / "ssh").write_text(f"#!/bin/sh\necho called >> {log}\ncat >/dev/null\n")
    (fake / "ssh").chmod(0o755)
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run(
        ["sh", str(root / "scripts/deploy-remote.sh"), "host"],
        env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "XLIB_DATA_DIR": str(tmp_path / "empty")},
        capture_output=True, text=True,
    )
    assert r.returncode != 0 and not log.exists()


def test_cache_from_an_older_key_format_is_not_reused(tmp_path, monkeypatch):
    import numpy as np
    from xlib import index

    monkeypatch.setattr(index, "embed", lambda cfg, texts, **kw: np.ones((len(texts), 3), dtype=np.float32))
    rows = _rows()
    cfg = Config(data_dir=tmp_path)
    old_keys = [f"{p['id']}:{index._hash(index.doc_text(p, 'text'))}" for p in rows]  # v1: hash of the full text
    np.savez(index.vector_path(tmp_path, cfg, "text"), keys=np.array(old_keys), vecs=np.zeros((len(rows), 3)))
    _, n = index.build_vectors(rows, cfg, tmp_path, "text")
    assert n == len(rows)


def test_remote_accepts_the_search_subcommand_word(tmp_path):
    import base64
    import json
    import subprocess

    fake = tmp_path / "bin"
    fake.mkdir()
    log = tmp_path / "argv.log"
    (fake / "ssh").write_text(f'#!/bin/sh\nfor a in "$@"; do echo "$a" >> {log}; done\necho "X 库 · 无相关"\nexit 1\n')
    (fake / "ssh").chmod(0o755)
    cfg = tmp_path / "remote.json"
    cfg.write_text(json.dumps({"ssh_target": "host", "remote_command": "/opt/xlib/run"}))
    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "XLIB_REMOTE_CONFIG": str(cfg)}
    def sent(argv):
        log.unlink(missing_ok=True)
        subprocess.run([sys.executable, str(root / "bin/xlib-remote"), *argv], env=env, capture_output=True, text=True)
        return log.read_text().splitlines()[-1]

    b64 = lambda q: base64.b64encode(q.encode()).decode()  # noqa: E731
    for argv in (["search", "验证瓶颈"], ["验证瓶颈"]):
        assert sent(argv) == f"/opt/xlib/run search --b64 {b64('验证瓶颈')} --top 5"
    assert sent(["search"]) == f"/opt/xlib/run search --b64 {b64('search')} --top 5"
    assert sent(["search", "--top", "3"]) == f"/opt/xlib/run search --b64 {b64('search')} --top 3"
    assert sent(["search", "search"]) == f"/opt/xlib/run search --b64 {b64('search')} --top 5"
