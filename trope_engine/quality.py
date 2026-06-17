from __future__ import annotations

import re
from collections import Counter
from typing import Any


ROLE_SEQUENCE = [
    "worldbuilding",
    "character",
    "plot",
    "relationship",
    "reveal",
    "theme",
    "scene",
    "ending",
]

FANTASY_TERMS = [
    "angel",
    "artifact",
    "bloodline",
    "castle",
    "chosen",
    "curse",
    "destiny",
    "dragon",
    "dream",
    "eldritch",
    "empire",
    "faerie",
    "fantasy",
    "fate",
    "ghost",
    "god",
    "heir",
    "king",
    "legend",
    "magic",
    "monster",
    "myth",
    "oracle",
    "prophecy",
    "queen",
    "quest",
    "realm",
    "ritual",
    "sacrifice",
    "secret",
    "sorcer",
    "spirit",
    "sword",
    "throne",
    "vampire",
    "villain",
    "war",
    "witch",
    "wizard",
]

GLOBAL_BAD_TERMS = [
    "fanservice",
    "panty",
    "crotch",
    "rosie palms",
    "dvd",
    "trailer",
    "credits",
    "casting",
    "commercial",
]

SERIOUS_BAD_TERMS = [
    "catch phrase",
    "gag",
    "joke",
    "parody",
    "running gag",
    "satire",
    "superhero",
]

ANTI_BAD_TERMS = [
    "catch phrase",
    "running gag",
]


def evaluate_pack(pack: dict[str, Any], *, mode: str | None = None) -> dict[str, Any]:
    resolved_mode = mode or pack.get("mode") or "serious"
    items = flatten_pack_items(pack)
    checks: list[dict[str, Any]] = []

    _check_duplicate_ids(items, checks)
    _check_near_duplicates(items, checks)
    _check_role_coverage(items, checks)
    _check_fantasy_relevance(items, resolved_mode, checks)
    _check_mode_terms(items, resolved_mode, checks)
    _check_overuse_balance(items, resolved_mode, checks)

    penalties = {"error": 20, "warn": 8, "info": 2}
    score = 100 - sum(penalties.get(check["severity"], 0) for check in checks)
    score = max(0, min(100, score))
    return {
        "score": score,
        "checks": checks,
        "summary": {
            "items": len(items),
            "errors": sum(1 for check in checks if check["severity"] == "error"),
            "warnings": sum(1 for check in checks if check["severity"] == "warn"),
            "info": sum(1 for check in checks if check["severity"] == "info"),
        },
    }


def flatten_pack_items(pack: dict[str, Any]) -> list[dict[str, Any]]:
    if "edited_tropes" in pack and isinstance(pack["edited_tropes"], list):
        return [dict(item) for item in pack["edited_tropes"]]

    items: list[dict[str, Any]] = []
    for role, entries in (pack.get("trope_sections") or {}).items():
        for entry in entries:
            item = dict(entry)
            item.setdefault("role", role)
            items.append(item)
    return items


def _check_duplicate_ids(items: list[dict[str, Any]], checks: list[dict[str, Any]]) -> None:
    counts = Counter(str(item.get("trope_id", "")) for item in items if item.get("trope_id"))
    duplicates = sorted(trope_id for trope_id, count in counts.items() if count > 1)
    if duplicates:
        checks.append(
            {
                "code": "duplicate_trope_ids",
                "severity": "error",
                "message": "The pack contains duplicate trope IDs.",
                "items": duplicates,
            }
        )


def _check_near_duplicates(items: list[dict[str, Any]], checks: list[dict[str, Any]]) -> None:
    groups: dict[str, list[str]] = {}
    for item in items:
        key = _canonical_name(str(item.get("name", "")))
        groups.setdefault(key, []).append(str(item.get("name", "")))
    duplicates = [names for names in groups.values() if len(set(names)) > 1]
    if duplicates:
        checks.append(
            {
                "code": "near_duplicate_names",
                "severity": "warn",
                "message": "The pack contains near-duplicate trope names.",
                "items": duplicates,
            }
        )


def _check_role_coverage(items: list[dict[str, Any]], checks: list[dict[str, Any]]) -> None:
    present = {str(item.get("role", "")).lower() for item in items}
    missing = [role for role in ROLE_SEQUENCE if role not in present]
    if missing:
        checks.append(
            {
                "code": "missing_role_coverage",
                "severity": "warn",
                "message": "The pack does not cover every target story role.",
                "items": missing,
            }
        )


def _check_fantasy_relevance(items: list[dict[str, Any]], mode: str, checks: list[dict[str, Any]]) -> None:
    if mode == "parody":
        return
    weak = []
    for item in items:
        genres = {str(value).lower() for value in item.get("genre_fit", [])}
        text = _item_text(item)
        if "fantasy" not in genres and not any(term in text for term in FANTASY_TERMS):
            weak.append(str(item.get("name", item.get("trope_id", ""))))
    if weak:
        checks.append(
            {
                "code": "weak_fantasy_relevance",
                "severity": "warn",
                "message": "Some serious/anti-pack tropes have weak fantasy relevance signals.",
                "items": weak,
            }
        )


def _check_mode_terms(items: list[dict[str, Any]], mode: str, checks: list[dict[str, Any]]) -> None:
    terms = list(GLOBAL_BAD_TERMS)
    if mode == "serious":
        terms.extend(SERIOUS_BAD_TERMS)
    elif mode == "anti":
        terms.extend(ANTI_BAD_TERMS)

    flagged = []
    for item in items:
        text = _item_text(item)
        hits = [term for term in terms if term in text]
        if hits:
            flagged.append({"name": item.get("name"), "terms": hits})
    if flagged:
        checks.append(
            {
                "code": "mode_inappropriate_terms",
                "severity": "warn",
                "message": "Some tropes match mode-inappropriate curation terms.",
                "items": flagged,
            }
        )


def _check_overuse_balance(items: list[dict[str, Any]], mode: str, checks: list[dict[str, Any]]) -> None:
    if mode == "parody" or not items:
        return
    high_count = sum(1 for item in items if item.get("overuse_risk") == "high")
    if high_count / len(items) > 0.5:
        checks.append(
            {
                "code": "high_overuse_ratio",
                "severity": "info",
                "message": "More than half of the pack is high-overuse; this may be intentional but should be reviewed.",
                "items": {"high_overuse": high_count, "total": len(items)},
            }
        )


def _canonical_name(name: str) -> str:
    text = name.lower()
    text = text.replace(" versus ", " vs ")
    text = text.replace(" vs. ", " vs ")
    text = text.replace(" vs ", " v ")
    words = [word for word in re.split(r"[^a-z0-9]+", text) if word and word not in {"the", "a", "an"}]
    collapsed = "".join(words)
    if collapsed.endswith("s") and len(collapsed) > 4:
        collapsed = collapsed[:-1]
    return collapsed


def _item_text(item: dict[str, Any]) -> str:
    return " ".join(
        str(item.get(field, "")).lower()
        for field in ["name", "trope_id", "description_hint", "use_in_story", "role"]
    )
