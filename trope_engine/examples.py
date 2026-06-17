from __future__ import annotations

from pathlib import Path
from typing import Any

from .search import resolve_trope
from .utils import iter_jsonl, preview


def find_examples(
    processed_dir: str | Path,
    trope_key: str,
    *,
    records: list[dict[str, Any]] | None = None,
    media: str | None = None,
    limit: int = 12,
) -> dict[str, Any]:
    directory = Path(processed_dir)
    examples_path = directory / "examples.jsonl"
    if not examples_path.exists():
        raise FileNotFoundError("Run normalize before viewing examples so examples.jsonl exists.")

    trope_id = trope_key
    trope_name = trope_key
    if records is not None:
        trope = resolve_trope(records, trope_key)
        trope_id = str(trope["trope_id"])
        trope_name = str(trope.get("display_name") or trope.get("name") or trope_id)

    found = []
    for example in iter_jsonl(examples_path):
        if example.get("trope_id") != trope_id:
            continue
        if media and example.get("media") != media:
            continue
        found.append(
            {
                "example_id": example.get("example_id"),
                "media": example.get("media"),
                "work_id": example.get("work_id"),
                "work_title": example.get("work_display_title") or example.get("work_title"),
                "trope_id": example.get("trope_id"),
                "trope_name": example.get("trope_display_name") or example.get("trope_name"),
                "example_text": preview(example.get("example_text", ""), 700),
            }
        )
        if len(found) >= limit:
            break

    return {
        "trope_id": trope_id,
        "name": trope_name,
        "examples": found,
    }
