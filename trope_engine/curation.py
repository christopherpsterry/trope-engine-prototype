from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_CURATION_PATH = Path("config") / "pack_curation.json"


def load_curation(path: str | Path | None = None) -> dict[str, Any]:
    curation_path = Path(path) if path else DEFAULT_CURATION_PATH
    if not curation_path.exists():
        return {
            "global": {},
            "modes": {},
            "score_adjustments": {
                "include_id_boost": 3.0,
                "prefer_term_boost": 0.12,
            },
        }
    return json.loads(curation_path.read_text(encoding="utf-8"))


def should_exclude_trope(trope: dict[str, Any], mode: str, curation: dict[str, Any] | None) -> bool:
    if not curation:
        return False
    trope_id = str(trope.get("trope_id", ""))
    excluded_ids = set(_values(curation, mode, "exclude_trope_ids"))
    if trope_id in excluded_ids:
        return True

    text = _trope_text(trope)
    return any(term in text for term in _values(curation, mode, "exclude_terms"))


def is_forced_include(trope: dict[str, Any], mode: str, curation: dict[str, Any] | None) -> bool:
    if not curation:
        return False
    trope_id = str(trope.get("trope_id", ""))
    return trope_id in set(_values(curation, mode, "include_trope_ids"))


def score_adjustment(trope: dict[str, Any], mode: str, curation: dict[str, Any] | None) -> float:
    if not curation:
        return 0.0

    score_settings = curation.get("score_adjustments", {})
    adjustment = 0.0
    if is_forced_include(trope, mode, curation):
        adjustment += float(score_settings.get("include_id_boost", 3.0))

    text = _trope_text(trope)
    prefer_hits = sum(1 for term in _values(curation, mode, "prefer_terms") if term in text)
    adjustment += prefer_hits * float(score_settings.get("prefer_term_boost", 0.12))
    return adjustment


def curation_summary(curation: dict[str, Any] | None, mode: str) -> dict[str, Any]:
    if not curation:
        return {}
    return {
        "global_exclude_terms": _values(curation, mode, "exclude_terms", global_only=True),
        "mode_exclude_terms": _values(curation, mode, "exclude_terms", mode_only=True),
        "global_prefer_terms": _values(curation, mode, "prefer_terms", global_only=True),
        "mode_prefer_terms": _values(curation, mode, "prefer_terms", mode_only=True),
        "include_trope_ids": _values(curation, mode, "include_trope_ids"),
        "exclude_trope_ids": _values(curation, mode, "exclude_trope_ids"),
    }


def _values(
    curation: dict[str, Any],
    mode: str,
    key: str,
    *,
    global_only: bool = False,
    mode_only: bool = False,
) -> list[str]:
    values: list[str] = []
    if not mode_only:
        values.extend(curation.get("global", {}).get(key, []))
    if not global_only:
        values.extend(curation.get("modes", {}).get(mode, {}).get(key, []))
    return [str(value).strip().lower() for value in values if str(value).strip()]


def _trope_text(trope: dict[str, Any]) -> str:
    return " ".join(
        str(trope.get(field, "")).lower()
        for field in ["trope_id", "name", "display_name", "slug", "description"]
    )
