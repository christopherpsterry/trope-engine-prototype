from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .search import resolve_trope
from .utils import iter_jsonl, preview


EXAMPLES_INDEX_SCHEMA_VERSION = "1"
DEFAULT_EXAMPLES_INDEX = Path("index") / "examples.sqlite3"


def default_examples_index_path(processed_dir: str | Path) -> Path:
    return Path(processed_dir) / DEFAULT_EXAMPLES_INDEX


def build_examples_index(
    processed_dir: str | Path,
    *,
    out_path: str | Path | None = None,
    max_examples_per_trope: int = 8,
    max_examples_per_media: int = 3,
    text_limit: int = 700,
) -> dict[str, Any]:
    directory = Path(processed_dir)
    examples_path = directory / "examples.jsonl"
    if not examples_path.exists():
        raise FileNotFoundError("Run normalize before building the examples index so examples.jsonl exists.")

    index_path = Path(out_path) if out_path else default_examples_index_path(directory)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = index_path.with_name(f"{index_path.stem}.tmp{index_path.suffix}")
    if temp_path.exists():
        temp_path.unlink()

    max_per_trope = max(1, int(max_examples_per_trope))
    max_per_media = max(0, int(max_examples_per_media))
    text_limit = max(80, int(text_limit))

    trope_counts: Counter[str] = Counter()
    media_counts: Counter[tuple[str, str]] = Counter()
    source_rows = 0
    indexed_rows = 0

    connection = sqlite3.connect(temp_path)
    try:
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute(
            """
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE examples (
                trope_id TEXT NOT NULL,
                media TEXT NOT NULL,
                rank INTEGER NOT NULL,
                example_json TEXT NOT NULL
            )
            """
        )

        batch: list[tuple[str, str, int, str]] = []
        for example in iter_jsonl(examples_path):
            source_rows += 1
            trope_id = str(example.get("trope_id") or "").strip()
            if not trope_id:
                continue

            media = str(example.get("media") or "")
            if trope_counts[trope_id] >= max_per_trope:
                continue
            if max_per_media and media_counts[(trope_id, media)] >= max_per_media:
                continue

            indexed_example = _example_payload(example, text_limit=text_limit)
            rank = trope_counts[trope_id]
            trope_counts[trope_id] += 1
            media_counts[(trope_id, media)] += 1
            indexed_rows += 1
            batch.append(
                (
                    trope_id,
                    media,
                    rank,
                    json.dumps(indexed_example, ensure_ascii=False, sort_keys=True),
                )
            )
            if len(batch) >= 10000:
                _insert_index_batch(connection, batch)
                batch.clear()

        if batch:
            _insert_index_batch(connection, batch)

        connection.execute("CREATE INDEX idx_examples_trope_rank ON examples (trope_id, rank)")
        connection.execute("CREATE INDEX idx_examples_trope_media_rank ON examples (trope_id, media, rank)")
        metadata = {
            "schema_version": EXAMPLES_INDEX_SCHEMA_VERSION,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "source": str(examples_path),
            "source_size": str(examples_path.stat().st_size),
            "source_mtime": str(examples_path.stat().st_mtime),
            "max_examples_per_trope": str(max_per_trope),
            "max_examples_per_media": str(max_per_media),
            "text_limit": str(text_limit),
            "source_rows": str(source_rows),
            "indexed_rows": str(indexed_rows),
            "indexed_tropes": str(len(trope_counts)),
        }
        connection.executemany(
            "INSERT INTO metadata (key, value) VALUES (?, ?)",
            sorted(metadata.items()),
        )
        connection.commit()
    except Exception:
        connection.close()
        if temp_path.exists():
            temp_path.unlink()
        raise
    else:
        connection.close()
        temp_path.replace(index_path)

    return {
        "output": str(index_path),
        "source": str(examples_path),
        "source_rows": source_rows,
        "indexed_rows": indexed_rows,
        "indexed_tropes": len(trope_counts),
        "max_examples_per_trope": max_per_trope,
        "max_examples_per_media": max_per_media,
        "text_limit": text_limit,
    }


def find_indexed_examples(
    processed_dir: str | Path,
    trope_id: str,
    *,
    media: str | None = None,
    limit: int = 12,
    index_path: str | Path | None = None,
) -> list[dict[str, Any]] | None:
    resolved_index_path = Path(index_path) if index_path else default_examples_index_path(processed_dir)
    if not resolved_index_path.exists():
        return None

    connection = sqlite3.connect(f"file:{resolved_index_path}?mode=ro", uri=True)
    try:
        if media:
            rows = connection.execute(
                """
                SELECT example_json
                FROM examples
                WHERE trope_id = ? AND media = ?
                ORDER BY rank
                LIMIT ?
                """,
                (trope_id, media, max(0, int(limit))),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT example_json
                FROM examples
                WHERE trope_id = ?
                ORDER BY rank
                LIMIT ?
                """,
                (trope_id, max(0, int(limit))),
            ).fetchall()
    finally:
        connection.close()
    return [json.loads(row[0]) for row in rows]


def examples_index_metadata(processed_dir: str | Path, *, index_path: str | Path | None = None) -> dict[str, str]:
    resolved_index_path = Path(index_path) if index_path else default_examples_index_path(processed_dir)
    if not resolved_index_path.exists():
        return {}

    connection = sqlite3.connect(f"file:{resolved_index_path}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT key, value FROM metadata").fetchall()
    finally:
        connection.close()
    return {str(key): str(value) for key, value in rows}


def find_examples(
    processed_dir: str | Path,
    trope_key: str,
    *,
    records: list[dict[str, Any]] | None = None,
    media: str | None = None,
    limit: int = 12,
) -> dict[str, Any]:
    directory = Path(processed_dir)
    trope_id = trope_key
    trope_name = trope_key
    if records is not None:
        trope = resolve_trope(records, trope_key)
        trope_id = str(trope["trope_id"])
        trope_name = str(trope.get("display_name") or trope.get("name") or trope_id)

    found = find_indexed_examples(directory, trope_id, media=media, limit=limit)
    source = "index" if found is not None else "examples.jsonl"
    if found is not None and len(found) >= limit:
        return {
            "trope_id": trope_id,
            "name": trope_name,
            "examples": found,
            "source": source,
        }

    examples_path = directory / "examples.jsonl"
    if not examples_path.exists():
        if found is not None:
            return {
                "trope_id": trope_id,
                "name": trope_name,
                "examples": found,
                "source": source,
            }
        raise FileNotFoundError(
            "Run normalize before viewing examples, or run build-index to create the local examples index."
        )

    found = found or []
    seen_ids = {example.get("example_id") for example in found if example.get("example_id")}
    for example in iter_jsonl(examples_path):
        if example.get("trope_id") != trope_id:
            continue
        if media and example.get("media") != media:
            continue
        if example.get("example_id") in seen_ids:
            continue
        found.append(_example_payload(example, text_limit=700))
        if len(found) >= limit:
            break

    return {
        "trope_id": trope_id,
        "name": trope_name,
        "examples": found,
        "source": source,
    }


def _insert_index_batch(connection: sqlite3.Connection, batch: list[tuple[str, str, int, str]]) -> None:
    connection.executemany(
        "INSERT INTO examples (trope_id, media, rank, example_json) VALUES (?, ?, ?, ?)",
        batch,
    )


def _example_payload(example: dict[str, Any], *, text_limit: int) -> dict[str, Any]:
    return {
        "example_id": example.get("example_id"),
        "media": example.get("media"),
        "work_id": example.get("work_id"),
        "work_title": example.get("work_display_title") or example.get("work_title"),
        "trope_id": example.get("trope_id"),
        "trope_name": example.get("trope_display_name") or example.get("trope_name"),
        "example_text": preview(example.get("example_text", ""), text_limit),
    }
