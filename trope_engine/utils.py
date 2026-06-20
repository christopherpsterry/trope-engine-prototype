from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

CORE_MEDIA_FILES = {
    "literature": "lit_tropes.csv",
    "film": "film_tropes.csv",
    "television": "tv_tropes.csv",
}

OPTIONAL_METADATA_FILES = {
    "literature": "lit_goodreads_match.csv",
    "film": "film_imdb_match.csv",
    "television": "tv_imdb_match.csv",
    "genderedness": "genderedness_filtered.csv",
}


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def resolve_raw_dir(path: str | Path) -> Path:
    root = Path(path)
    candidates = [
        root,
        root / "TVTropesData",
        root / "TVTropesData" / "TVTropesData",
    ]
    for candidate in candidates:
        if (candidate / "tropes.csv").exists():
            return candidate
    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not find tropes.csv in: {checked}")


def iter_csv(path: str | Path) -> Iterator[dict[str, str]]:
    raise_csv_field_limit()
    with Path(path).open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield {key or "source_index": value for key, value in row.items()}


def read_csv_header(path: str | Path) -> list[str]:
    raise_csv_field_limit()
    with Path(path).open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        return [field or "source_index" for field in (reader.fieldnames or [])]


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    return count


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip()


_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


def split_camel(name: str) -> str:
    spaced = _CAMEL_BOUNDARY.sub(" ", name or "")
    spaced = spaced.replace("_", " ").replace("-", " ")
    return clean_text(spaced) or name


def slugify(value: str) -> str:
    lowered = split_camel(value).lower()
    slug = _SLUG_PATTERN.sub("-", lowered).strip("-")
    return slug or "unknown"


def stable_id(*parts: str, length: int = 16) -> str:
    digest = hashlib.sha1("::".join(parts).encode("utf-8", errors="replace")).hexdigest()
    return digest[:length]


def preview(value: str | None, limit: int = 180) -> str:
    text = clean_text(value)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."
