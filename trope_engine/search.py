from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from .utils import iter_jsonl, preview


SearchRecord = dict[str, Any]


def load_trope_stats(
    processed_dir: str | Path = "data/processed",
    *,
    enrichment_path: str | Path | None = None,
) -> list[SearchRecord]:
    path = Path(processed_dir) / "trope_stats.jsonl"
    if not path.exists():
        raise FileNotFoundError("Run analytics before search so trope_stats.jsonl exists.")
    records = list(iter_jsonl(path))
    if enrichment_path:
        merge_enrichment(records, enrichment_path)
    return records


def merge_enrichment(records: list[SearchRecord], enrichment_path: str | Path) -> None:
    path = Path(enrichment_path)
    if not path.exists():
        raise FileNotFoundError(f"Enrichment file does not exist: {path}")

    by_id = {record["trope_id"]: record for record in records}
    for item in iter_jsonl(path):
        trope_id = item.get("trope_id")
        if trope_id not in by_id:
            continue
        llm_tags = item.get("llm_tags") or item.get("tags") or {}
        if llm_tags:
            by_id[trope_id]["llm_tags"] = llm_tags
            by_id[trope_id]["effective_tags"] = {**by_id[trope_id].get("heuristic_tags", {}), **llm_tags}
        notes = item.get("notes")
        if notes:
            by_id[trope_id]["enrichment_notes"] = notes


def effective_tags(record: SearchRecord) -> dict[str, Any]:
    return record.get("effective_tags") or record.get("llm_tags") or record.get("heuristic_tags", {})


def summarize_record(record: SearchRecord, *, full_description: bool = False) -> SearchRecord:
    tags = effective_tags(record)
    description = record.get("description", "")
    return {
        "trope_id": record.get("trope_id"),
        "name": record.get("display_name") or record.get("name"),
        "example_count": record.get("example_count", 0),
        "work_count": record.get("work_count", 0),
        "media_counts": record.get("media_counts", {}),
        "narrative_roles": tags.get("narrative_roles", []),
        "genre_fit": tags.get("genre_fit", []),
        "emotional_flavors": tags.get("emotional_flavors", []),
        "overuse_risk": tags.get("overuse_risk"),
        "parody_potential": tags.get("parody_potential"),
        "inversion_potential": tags.get("inversion_potential"),
        "description": description if full_description else preview(description, 260),
    }


def resolve_trope(records: Iterable[SearchRecord], key: str) -> SearchRecord:
    query = key.strip().lower()
    if not query:
        raise ValueError("Trope id or name is required.")

    all_records = list(records)
    exact_candidates = []
    substring_candidates = []
    for record in all_records:
        values = [
            str(record.get("trope_id", "")).lower(),
            str(record.get("name", "")).lower(),
            str(record.get("display_name", "")).lower(),
            str(record.get("slug", "")).lower(),
        ]
        if query in values:
            exact_candidates.append(record)
        elif any(query in value for value in values):
            substring_candidates.append(record)

    if exact_candidates:
        return sorted(exact_candidates, key=lambda item: -int(item.get("example_count", 0)))[0]
    if substring_candidates:
        return sorted(substring_candidates, key=lambda item: -int(item.get("example_count", 0)))[0]
    raise LookupError(f"No trope matched {key!r}.")


def search_tropes(
    records: Iterable[SearchRecord],
    *,
    query: str = "",
    role: str | None = None,
    genre: str | None = None,
    flavor: str | None = None,
    risk: str | None = None,
    min_examples: int = 0,
    limit: int = 20,
) -> list[SearchRecord]:
    scored: list[tuple[float, SearchRecord]] = []
    terms = _terms(query)
    for record in records:
        if not _passes_filters(record, role=role, genre=genre, flavor=flavor, risk=risk, min_examples=min_examples):
            continue
        score = _query_score(record, terms)
        if terms and score <= 0:
            continue
        score += _popularity_score(record)
        scored.append((score, record))

    scored.sort(key=lambda item: (-item[0], -int(item[1].get("example_count", 0)), item[1].get("display_name", "")))
    return [summarize_record(record) for _score, record in scored[:limit]]


def top_tropes(
    records: Iterable[SearchRecord],
    *,
    role: str | None = None,
    genre: str | None = None,
    flavor: str | None = None,
    risk: str | None = None,
    min_examples: int = 0,
    sort: str = "examples",
    limit: int = 20,
) -> list[SearchRecord]:
    filtered = [
        record
        for record in records
        if _passes_filters(record, role=role, genre=genre, flavor=flavor, risk=risk, min_examples=min_examples)
    ]
    filtered.sort(key=lambda record: (-_sort_value(record, sort), record.get("display_name", "")))
    return [summarize_record(record) for record in filtered[:limit]]


def related_tropes(records: Iterable[SearchRecord], key: str, *, limit: int = 20) -> dict[str, Any]:
    all_records = list(records)
    base = resolve_trope(all_records, key)
    by_id = {record["trope_id"]: record for record in all_records}
    related = []
    for neighbor in base.get("top_cooccurring_tropes", [])[:limit]:
        record = by_id.get(neighbor.get("trope_id"), {})
        summary = summarize_record(record) if record else {"trope_id": neighbor.get("trope_id"), "name": neighbor.get("name")}
        summary["shared_work_count"] = neighbor.get("shared_work_count", 0)
        summary["jaccard"] = neighbor.get("jaccard", 0.0)
        related.append(summary)
    return {
        "trope": summarize_record(base, full_description=True),
        "related": related,
    }


def record_as_json(record: SearchRecord) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True)


def _terms(query: str) -> list[str]:
    return [term for term in re.split(r"[^a-z0-9]+", query.lower()) if term]


def _text(record: SearchRecord) -> str:
    tags = effective_tags(record)
    parts = [
        record.get("display_name", ""),
        record.get("name", ""),
        record.get("slug", ""),
        record.get("description", ""),
        " ".join(tags.get("narrative_roles", [])),
        " ".join(tags.get("genre_fit", [])),
        " ".join(tags.get("emotional_flavors", [])),
    ]
    return " ".join(str(part).lower() for part in parts)


def _query_score(record: SearchRecord, terms: list[str]) -> float:
    if not terms:
        return 0.0
    text = _text(record)
    display = str(record.get("display_name", "")).lower()
    slug = str(record.get("slug", "")).lower()
    score = 0.0
    for term in terms:
        if term in slug:
            score += 3.0
        if term in display:
            score += 2.0
        if term in text:
            score += 1.0
    return score


def _popularity_score(record: SearchRecord) -> float:
    tags = effective_tags(record)
    return float(tags.get("popularity_score", 0.0))


def _passes_filters(
    record: SearchRecord,
    *,
    role: str | None,
    genre: str | None,
    flavor: str | None,
    risk: str | None,
    min_examples: int,
) -> bool:
    if int(record.get("example_count", 0)) < min_examples:
        return False
    tags = effective_tags(record)
    if role and role not in tags.get("narrative_roles", []):
        return False
    if genre and genre not in tags.get("genre_fit", []):
        return False
    if flavor and flavor not in tags.get("emotional_flavors", []):
        return False
    if risk and risk != tags.get("overuse_risk"):
        return False
    return True


def _sort_value(record: SearchRecord, sort: str) -> float:
    tags = effective_tags(record)
    if sort == "works":
        return float(record.get("work_count", 0))
    if sort == "popularity":
        return float(tags.get("popularity_score", 0.0))
    if sort == "parody":
        return float(tags.get("parody_potential", 0.0))
    if sort == "inversion":
        return float(tags.get("inversion_potential", 0.0))
    return float(record.get("example_count", 0))
