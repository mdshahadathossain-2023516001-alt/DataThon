"""Offline retrieval from the pinned Bengali Wikipedia snapshot."""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby
from pathlib import Path


def normalized(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def words(text: str) -> set[str]:
    groups = groupby(normalized(text), lambda char: unicodedata.category(char)[0] in "LMN")
    return {token for is_word, chars in groups if is_word and len(token := "".join(chars)) >= 2}


def _article(path: Path) -> tuple[str, str, str, int]:
    with path.open(encoding="utf-8") as stream:
        row = json.load(stream)
    return normalized(row["title"]), normalized(row["content"][:16000]), row["url"], row.get("revid", 0)


def build_index(corpus: Path, index: Path) -> int:
    """Index articles and retain their URLs and revision IDs for attribution."""
    paths = sorted(corpus.glob("*.json"))
    if not paths or index.exists():
        raise ValueError("Expected a directory of Wikipedia article JSON files and a new index path.")
    with sqlite3.connect(index) as conn, ThreadPoolExecutor(max_workers=12) as pool:
        conn.execute("PRAGMA cache_size=-131072")
        conn.execute("""CREATE VIRTUAL TABLE articles USING fts5(title, body, url UNINDEXED,
                        revision UNINDEXED, tokenize="unicode61 categories 'L* N* Co M*'")""")
        conn.execute("CREATE VIRTUAL TABLE term_stats USING fts5vocab(articles, 'row')")
        for start in range(0, len(paths), 512):
            rows = pool.map(_article, paths[start : start + 512])
            conn.executemany("INSERT INTO articles VALUES (?, ?, ?, ?)", rows)
            if (start // 512) % 20 == 0:
                conn.commit()
                print(f"Indexed {min(start + 512, len(paths))}/{len(paths)} articles", flush=True)
        conn.execute("INSERT INTO articles(articles) VALUES ('optimize')")
    return len(paths)


class WikiIndex:
    def __init__(self, index: str):
        uri = Path(index).resolve().as_uri()
        self.conn = sqlite3.connect(f"{uri}?mode=ro", uri=True)

    @lru_cache(maxsize=32768)
    def _documents(self, token: str):
        row = self.conn.execute("SELECT doc FROM term_stats WHERE term = ?", (token,)).fetchone()
        return row[0] if row else None

    def _terms(self, value: str, limit: int):
        found = ((self._documents(word), word) for word in words(value))
        return [word for _, word in sorted((count, word) for count, word in found if count)[:limit]]

    def context(self, question: str, options: list[str]) -> str:
        question_terms = self._terms(question, 7)
        option_terms = self._terms(" ".join(sorted(options)), 10)
        if not question_terms or not option_terms:
            return ""
        query = " AND ".join("(" + " OR ".join(f'"{token}"' for token in terms) + ")"
                             for terms in (question_terms, option_terms))
        rows = self.conn.execute(
            "SELECT title, body FROM articles WHERE articles MATCH ? "
            "ORDER BY bm25(articles, 3.0, 1.0, 0.0, 0.0), rowid LIMIT 3", (query,)
        ).fetchall()
        question_set, option_set = set(question_terms), set(option_terms)
        excerpts = []
        for title, body in rows:
            sentences = [piece.strip() for piece in re.split(r"[।!?\n]+", body) if len(piece.strip()) >= 18]
            if not sentences:
                continue

            def relevance(sentence):
                tokens = words(sentence)
                return 2 * len(tokens & question_set) + len(tokens & option_set)

            best = sorted(range(len(sentences)), key=lambda i: -relevance(sentences[i]))[:2]
            excerpt = "। ".join(sentences[i][:200] for i in sorted(best))
            excerpts.append(f"{title} — {excerpt}")
        return "\n".join(excerpts)
