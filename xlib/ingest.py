"""Build the post table from an x-filter archive.

Input: a bundle .md (files joined under `## <path>` headings) or an `intel/` directory.
Output: posts.jsonl, one post per line, keyed by post ID. Rerunning on the same input gives the same file.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

STATUS_RE = re.compile(r"https?://(?:x|twitter)\.com/([A-Za-z0-9_]+)/status/(\d+)")
FULLTEXT_HEAD_RE = re.compile(r"^###### @([A-Za-z0-9_]+) · (\d+) · (\S+)")
FULLTEXT_HEAD_ALT_RE = re.compile(r"^###### 原帖 (\d+)")
FILE_HEAD_RE = re.compile(r"^## (intel/\S+\.md)\s*$")
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
QTAG_RE = re.compile(r"\bQ(\d{1,2})\b")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")

# Sections whose links the filter itself marked as not kept.
KEPT_SECTION_RE = re.compile(r"^(匹配|命中|matches|keepers)", re.IGNORECASE)
EXCLUDED_SECTION_RE = re.compile(
    r"静音|mute|低可信|skip|跳过|诱饵|bait|状态|coverage|run state|未收录|未收藏|near miss", re.IGNORECASE
)


def section_kept(section: str) -> bool:
    return bool(KEPT_SECTION_RE.match(section)) or not EXCLUDED_SECTION_RE.search(section)
KIND_BY_DIR = {"digests": "digest", "grapeot": "grapeot", "saved": "saved", "poteto": "poteto"}


@dataclass
class Post:
    id: str
    author: str
    created_at: str | None = None
    text: str | None = None
    kept: bool = False
    first_seen: str | None = None
    notes: list[dict] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"https://x.com/{self.author}/status/{self.id}"

    def to_json(self) -> dict:
        q_tags = sorted({q for n in self.notes for q in n["q_tags"]}, key=lambda q: int(q[1:]))
        return {
            "id": self.id,
            "author": self.author,
            "url": self.url,
            "created_at": self.created_at,
            "text": self.text,
            "kept": self.kept,
            "first_seen": self.first_seen,
            "q_tags": q_tags,
            "notes": self.notes,
        }


def split_bundle(text: str) -> list[tuple[str, list[str]]]:
    files: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for line in text.splitlines():
        m = FILE_HEAD_RE.match(line)
        if m:
            current = (m.group(1), [])
            files.append(current)
        elif current is not None:
            current[1].append(line)
    return files


def read_intel_dir(root: Path) -> list[tuple[str, list[str]]]:
    return [
        ("intel/" + p.relative_to(root).as_posix(), p.read_text(encoding="utf-8").splitlines())
        for p in sorted(root.rglob("*.md"))
    ]


def file_kind(path: str) -> str | None:
    parts = path.split("/")
    return KIND_BY_DIR.get(parts[1]) if len(parts) > 2 else None


def clean_note(line: str) -> str:
    line = MD_LINK_RE.sub(r"\1", line).replace("**", "")
    line = STATUS_RE.sub("", line)
    line = re.sub(r"\(\d{4}-\d{2}-\d{2}[^)]*\)", "", line)
    line = re.sub(r"^\W*(post|帖子|链接|link|keeper|原帖)\s*[:：]\s*", "", line.strip(" -*>\t"), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", line).strip(" →:：")


BLOCK_SKIP_RE = re.compile(r"^\W*(id|bookmarked|链接|link)\W*[:：]", re.IGNORECASE)


def block_note(lines: list[str], i: int, limit: int = 400) -> str:
    """Join the non-blank lines around line i, stopping at blank lines and #### headings."""
    lo = i
    while lo > 0 and lines[lo - 1].strip() and not lines[lo - 1].startswith("#### "):
        lo -= 1
        if lines[lo].startswith("##### "):
            break
    hi = i
    while hi + 1 < len(lines) and lines[hi + 1].strip() and not lines[hi + 1].startswith("#"):
        hi += 1
    parts = []
    for j in range(lo, hi + 1):
        if j == i or BLOCK_SKIP_RE.match(lines[j].strip(" -*")):
            continue
        text = clean_note(lines[j].lstrip("#").strip())
        text = re.sub(r"^\W*(summary|why)\W*[:：]\s*", "", text, flags=re.IGNORECASE)
        if text:
            parts.append(text)
    return " ".join(parts)[:limit].strip()


def parse_fulltext(lines: list[str], start: int) -> str:
    body: list[str] = []
    for line in lines[start:]:
        if line.startswith("#"):
            break
        if line.startswith(">"):
            body.append(line[1:].strip())
    return "\n".join(body).strip()


def ingest(files: list[tuple[str, list[str]]]) -> dict[str, Post]:
    posts: dict[str, Post] = {}

    def get(pid: str, author: str) -> Post:
        post = posts.get(pid)
        if post is None:
            post = posts[pid] = Post(id=pid, author=author)
        elif post.author == "i" and author != "i":
            post.author = author
        return post

    for path, lines in files:
        kind = file_kind(path)
        if kind is None:
            continue
        m = DATE_RE.search(path)
        file_date = m.group(1) if m else None
        section = ""
        in_fulltext = False
        for i, line in enumerate(lines):
            if line.startswith("#### "):
                section = line[5:].strip()
                in_fulltext = section.startswith("原文全文")
                continue
            if in_fulltext:
                h = FULLTEXT_HEAD_RE.match(line)
                alt = FULLTEXT_HEAD_ALT_RE.match(line)
                if h:
                    post = get(h.group(2), h.group(1))
                    post.created_at = post.created_at or h.group(3)
                elif alt:
                    post = get(alt.group(1), "i")
                else:
                    continue
                text = parse_fulltext(lines, i + 1)
                if text and (post.text is None or len(text) > len(post.text)):
                    post.text = text
                continue
            kept_here = section_kept(section)
            for author, pid in STATUS_RE.findall(line):
                post = get(pid, author)
                note = {
                    "date": file_date,
                    "kind": kind,
                    "file": path,
                    "section": section,
                    "kept": kept_here,
                    "q_tags": [f"Q{q}" for q in QTAG_RE.findall(line)],
                    "note": clean_note(line),
                }
                if len(note["note"]) < 12 or note["note"].lower().startswith("id:"):
                    # The link sits on its own line; the note is the item block around it,
                    # or, failing that, the section heading.
                    note["note"] = block_note(lines, i) or re.sub(r"[（(]\d{15,}[）)]", "", section).strip()
                if note not in post.notes:
                    post.notes.append(note)
                post.kept = post.kept or kept_here
                if file_date and (post.first_seen is None or file_date < post.first_seen):
                    post.first_seen = file_date
    return posts


def load(source: Path) -> dict[str, Post]:
    if source.is_dir():
        files = read_intel_dir(source)
    else:
        files = split_bundle(source.read_text(encoding="utf-8"))
    return ingest(files)


def write_jsonl(posts: dict[str, Post], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(posts.values(), key=lambda p: int(p.id))
    with out.open("w", encoding="utf-8") as fh:
        for p in rows:
            fh.write(json.dumps(p.to_json(), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
