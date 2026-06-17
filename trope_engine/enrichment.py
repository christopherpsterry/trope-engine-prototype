from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .search import load_trope_stats, search_tropes
from .utils import preview, write_jsonl


EXPECTED_LLM_TAG_SCHEMA = {
    "narrative_roles": ["character", "relationship", "plot", "worldbuilding", "theme", "scene", "reveal", "ending"],
    "genre_fit": ["fantasy", "romance", "horror", "science_fiction", "mystery", "adventure", "comedy", "general"],
    "emotional_flavors": ["tragic", "triumphant", "uncanny", "comic", "romantic", "awe", "suspense", "moral_pressure", "dramatic"],
    "overuse_risk": "low | medium | high",
    "parody_potential": "0.0 to 1.0",
    "inversion_potential": "0.0 to 1.0",
    "fantasy_story_fit": "0.0 to 1.0",
    "novel_prompt_usefulness": "0.0 to 1.0",
    "content_notes": "short string",
}


def export_enrichment_batch(
    processed_dir: str | Path = "data/processed",
    *,
    out_path: str | Path = "data/enrichment/trope_enrichment_requests.jsonl",
    query: str = "",
    role: str | None = None,
    genre: str | None = None,
    min_examples: int = 25,
    limit: int = 100,
) -> dict[str, Any]:
    records = load_trope_stats(processed_dir)
    if query or role or genre:
        summaries = search_tropes(
            records,
            query=query,
            role=role,
            genre=genre,
            min_examples=min_examples,
            limit=limit,
        )
        ids = {summary["trope_id"] for summary in summaries}
        selected = [record for record in records if record["trope_id"] in ids]
    else:
        selected = [
            record
            for record in sorted(records, key=lambda item: -int(item.get("example_count", 0)))
            if int(record.get("example_count", 0)) >= min_examples
        ][:limit]

    requests = [_request_record(record) for record in selected[:limit]]
    count = write_jsonl(out_path, requests)
    return {
        "output": str(out_path),
        "requests": count,
        "expected_response_shape": {
            "trope_id": "same trope_id as request",
            "llm_tags": EXPECTED_LLM_TAG_SCHEMA,
            "notes": "optional short rationale",
        },
    }


def apply_enrichment(
    input_path: str | Path,
    *,
    out_path: str | Path = "data/processed/trope_enrichment.jsonl",
) -> dict[str, Any]:
    normalized = []
    errors = []
    with Path(input_path).open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {index}: invalid JSON: {exc}")
                continue

            trope_id = str(item.get("trope_id", "")).strip()
            tags = item.get("llm_tags") or item.get("tags")
            if not trope_id:
                errors.append(f"line {index}: missing trope_id")
                continue
            if not isinstance(tags, dict):
                errors.append(f"line {index}: missing llm_tags object")
                continue

            normalized.append(
                {
                    "trope_id": trope_id,
                    "llm_tags": _clean_tags(tags),
                    "notes": str(item.get("notes", "")).strip(),
                }
            )

    if errors:
        raise ValueError("Invalid enrichment input:\n" + "\n".join(errors[:20]))

    count = write_jsonl(out_path, normalized)
    return {
        "input": str(input_path),
        "output": str(out_path),
        "enriched_tropes": count,
    }


def _request_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "trope_id": record["trope_id"],
        "name": record.get("display_name") or record.get("name"),
        "description": preview(record.get("description", ""), 1200),
        "example_count": record.get("example_count", 0),
        "work_count": record.get("work_count", 0),
        "media_counts": record.get("media_counts", {}),
        "heuristic_tags": record.get("heuristic_tags", {}),
        "expected_llm_tags": EXPECTED_LLM_TAG_SCHEMA,
        "prompt": (
            "Classify this TV Tropes-derived trope for use in a fantasy novel planning engine. "
            "Return one JSON object with trope_id, llm_tags, and optional notes. "
            "Use concise labels, prefer the provided schema, and do not copy long source text."
        ),
    }


def _clean_tags(tags: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(tags)
    for numeric_key in [
        "parody_potential",
        "inversion_potential",
        "fantasy_story_fit",
        "novel_prompt_usefulness",
    ]:
        if numeric_key in cleaned:
            try:
                cleaned[numeric_key] = max(0.0, min(1.0, float(cleaned[numeric_key])))
            except (TypeError, ValueError):
                cleaned.pop(numeric_key)
    return cleaned
