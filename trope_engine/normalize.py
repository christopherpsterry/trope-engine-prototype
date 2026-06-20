from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .tagging import tag_trope
from .utils import (
    CORE_MEDIA_FILES,
    clean_text,
    iter_csv,
    resolve_raw_dir,
    slugify,
    split_camel,
    stable_id,
    write_json,
    write_jsonl,
)


def load_raw_tropes(raw_dir: Path) -> dict[str, dict[str, Any]]:
    tropes: dict[str, dict[str, Any]] = {}
    for row in iter_csv(raw_dir / "tropes.csv"):
        trope_id = clean_text(row.get("TropeID"))
        name = clean_text(row.get("Trope"))
        if not trope_id and name:
            trope_id = stable_id("trope", name, length=8)
        if not trope_id:
            continue
        description = clean_text(row.get("Description"))
        tropes[trope_id] = {
            "trope_id": trope_id,
            "name": name,
            "display_name": split_camel(name),
            "slug": slugify(name),
            "description": description,
            "heuristic_tags": tag_trope(name, description),
            "source": {
                "file": "tropes.csv",
                "source_index": clean_text(row.get("source_index")),
            },
        }
    return tropes


def iter_normalized_examples(
    raw_dir: Path,
    *,
    limit_examples: int | None = None,
    limit_per_media: int | None = None,
) -> Iterator[dict[str, Any]]:
    emitted = 0
    for media, filename in CORE_MEDIA_FILES.items():
        per_media_count = 0
        path = raw_dir / filename
        if not path.exists():
            continue
        for row in iter_csv(path):
            if limit_examples is not None and emitted >= limit_examples:
                return
            if limit_per_media is not None and per_media_count >= limit_per_media:
                break

            source_index = clean_text(row.get("source_index"))
            title = clean_text(row.get("Title"))
            trope_name = clean_text(row.get("Trope"))
            trope_id = clean_text(row.get("trope_id")) or stable_id("trope", trope_name, length=8)
            work_id = clean_text(row.get("title_id")) or stable_id(media, title, length=12)
            example_text = clean_text(row.get("Example"))
            example_id = f"{media}:{source_index}" if source_index else stable_id(media, work_id, trope_id, example_text)

            yield {
                "example_id": example_id,
                "media": media,
                "work_id": work_id,
                "work_title": title,
                "work_display_title": split_camel(title),
                "trope_id": trope_id,
                "trope_name": trope_name,
                "trope_display_name": split_camel(trope_name),
                "example_text": example_text,
                "source": {
                    "file": filename,
                    "source_index": source_index,
                },
            }
            emitted += 1
            per_media_count += 1  # noqa: SIM113 - explicit counter enforces per-media limit.


def normalize_dataset(
    raw_dir: str | Path,
    out_dir: str | Path = "data/processed",
    *,
    limit_examples: int | None = None,
    limit_per_media: int | None = None,
) -> dict[str, Any]:
    resolved = resolve_raw_dir(raw_dir)
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tropes = load_raw_tropes(resolved)
    trope_count = write_jsonl(output_dir / "tropes.jsonl", tropes.values())

    works: dict[str, dict[str, Any]] = {}
    work_tropes: dict[str, set[str]] = defaultdict(set)

    examples_path = output_dir / "examples.jsonl"
    example_count = 0
    with examples_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in iter_normalized_examples(
            resolved,
            limit_examples=limit_examples,
            limit_per_media=limit_per_media,
        ):
            work_id = record["work_id"]
            trope_id = record["trope_id"]
            work_tropes[work_id].add(trope_id)
            if work_id not in works:
                works[work_id] = {
                    "work_id": work_id,
                    "title": record["work_title"],
                    "display_title": record["work_display_title"],
                    "slug": slugify(record["work_title"]),
                    "media": record["media"],
                    "example_count": 0,
                    "trope_count": 0,
                    "trope_ids": [],
                    "source_files": set(),
                }
            works[work_id]["example_count"] += 1
            works[work_id]["source_files"].add(record["source"]["file"])

            import json

            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            example_count += 1

    work_records = []
    for work_id, work in works.items():
        trope_ids = sorted(work_tropes[work_id])
        work["trope_ids"] = trope_ids
        work["trope_count"] = len(trope_ids)
        work["source_files"] = sorted(work["source_files"])
        work_records.append(work)
    work_records.sort(key=lambda item: (item["media"], item["title"], item["work_id"]))
    work_count = write_jsonl(output_dir / "works.jsonl", work_records)

    summary = {
        "raw_dir": str(resolved),
        "out_dir": str(output_dir),
        "limits": {
            "limit_examples": limit_examples,
            "limit_per_media": limit_per_media,
        },
        "tropes": trope_count,
        "examples": example_count,
        "works": work_count,
        "outputs": {
            "tropes": str(output_dir / "tropes.jsonl"),
            "examples": str(examples_path),
            "works": str(output_dir / "works.jsonl"),
        },
    }
    write_json(output_dir / "normalization_summary.json", summary)
    return summary
