# xlib

Search your own curated X posts while you discuss or research something, and see which of them bear on the answer.

xlib reads an archive of posts that a filter has already selected (daily digests, saved posts, per-author notes), builds one row per post ID, and ranks the rows for a question with BM25, embeddings, or both. Every search prints a fixed block, so the reader can tell the library ran and what it returned:

```text
X 库 · 命中 2 条（hybrid，758 条中）
[X1] @alice · 收于 2026-11-20 · Q4/Q9 · https://x.com/alice/status/100
     当初的标注：Q9/Q4：审代码比写代码慢，agent 写得快但验收跟不上。
[X2] ...
先不看这些帖子，独立写完回答，正文不引用它们；答完后另起一节「X 库里相关的」，每条一行：[Xn] @作者：这条帖子和回答的哪一点有关、补充了什么；标注看不出内容或不相关的不列，都不列就写「无」。
```

When nothing clears the calibrated floor it prints one line, `X 库 · 无相关`, and exits 1.

## What is in this repo and what is not

The repo holds code, the eval harness, and synthetic test data. Post text, notes, eval labels and vectors stay in the data directory (default `~/.local/share/xlib`, set by `data_dir`), which is never committed. The X developer terms allow sharing post IDs, so publish IDs if you want to share a list, not post text.

## Setup

Python 3.11+ and numpy.

```bash
mkdir -p ~/.config/xlib
cat > ~/.config/xlib/config.toml <<'EOF'
base_url = "http://localhost:11434/v1"   # any OpenAI-compatible /v1/embeddings endpoint
model = "qwen3-embedding:8b"
data_dir = "~/.local/share/xlib"
# keychain_service = "my-embedding-key"  # macOS Keychain item; or set XLIB_API_KEY
EOF
```

## Use

```bash
bin/xlib ingest path/to/archive-bundle.md    # or path/to/intel/
bin/xlib embed                               # only new or changed posts are sent
bin/xlib eval path/to/archive-bundle.md      # picks mode, variant and floor; writes thresholds.json
bin/xlib search "瓶颈是不是已经从写代码移到验证"
```

`XLIB_OFFLINE=1` skips the embedding endpoint; search falls back to BM25 and says so in the block. The endpoint answering 409 (GPU busy) or 503 is retried with backoff; on failure, cached vectors are kept and the next run continues.

## Archive format

Markdown files under `intel/<kind>/YYYY-MM-DD-*.md` with kind `digests`, `grapeot`, `saved` or `poteto`. A post is any `x.com/<handle>/status/<id>` link. A link counts as selected unless its `####` section is a skip, mute, bait or low-confidence list. Full text comes from a `#### 原文全文` section with `###### @handle · <id> · <timestamp>` headers and `>` quoted lines. A bundle is the same files joined under `## intel/...` headings.

## Evaluation

See [EVALS.md](EVALS.md). Two query sets are derived from the archive itself, so nobody hand-picks answers: weekly-review themes (labels: posts by the authors a theme names, inside that week) and per-post notes as paraphrase queries against the post text alone.

## Use from an agent

[skill/SKILL.md](skill/SKILL.md) tells an agent when to call `xlib search` during a discussion or research task: answer first, then list the posts that bear on the answer. EVALS.md has the blind A/B behind that order.
