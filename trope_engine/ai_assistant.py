from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from typing import Any

from .curation import should_exclude_trope
from .generate import MODE_LABELS, ROLE_SEQUENCE, build_pack_from_items
from .llm import DEFAULT_RESPONSES_URL, call_structured_response
from .quality import evaluate_pack
from .search import effective_tags
from .utils import preview

AI_PACK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "author_note", "lore_prompt", "outline_constraints", "selected_tropes", "notes"],
    "properties": {
        "label": {"type": "string"},
        "author_note": {"type": "string"},
        "lore_prompt": {"type": "string"},
        "outline_constraints": {
            "type": "array",
            "items": {"type": "string"},
        },
        "selected_tropes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["trope_id", "role", "use_in_story", "rationale"],
                "properties": {
                    "trope_id": {"type": "string"},
                    "role": {"type": "string", "enum": ROLE_SEQUENCE},
                    "use_in_story": {"type": "string"},
                    "rationale": {"type": "string"},
                },
            },
        },
        "notes": {"type": "string"},
    },
}


LlmPackClient = Callable[[dict[str, Any]], dict[str, Any]]


def ai_assistant_status(*, model: str | None = None, api_key: str | None = None) -> dict[str, Any]:
    resolved_model = model or os.environ.get("OPENAI_MODEL")
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    return {
        "api_key_configured": bool(resolved_key),
        "model": resolved_model,
        "ready": bool(resolved_key and resolved_model),
    }


def build_ai_pack(
    records: list[dict[str, Any]],
    *,
    prompt: str,
    mode: str = "serious",
    count: int = 16,
    candidate_limit: int = 80,
    curation: dict[str, Any] | None = None,
    locked_items: list[dict[str, Any]] | None = None,
    use_llm: bool = True,
    model: str | None = None,
    api_key: str | None = None,
    api_url: str = DEFAULT_RESPONSES_URL,
    timeout: int = 90,
    llm_client: LlmPackClient | None = None,
) -> dict[str, Any]:
    clean_prompt = " ".join(prompt.split())
    if not clean_prompt:
        raise ValueError("An AI pack prompt is required.")
    if mode not in MODE_LABELS:
        raise ValueError(f"Unknown mode: {mode}")

    target_count = max(4, min(40, int(count)))
    shortlist_limit = max(target_count, min(200, int(candidate_limit)))
    locked = [dict(item) for item in (locked_items or []) if isinstance(item, dict) and item.get("locked")]
    candidates = build_candidate_shortlist(
        records,
        prompt=clean_prompt,
        mode=mode,
        limit=shortlist_limit,
        curation=curation,
        exclude_ids={str(item.get("trope_id")) for item in locked if item.get("trope_id")},
    )
    if not candidates:
        raise ValueError("No candidate tropes matched the AI pack prompt.")

    request_payload = _request_payload(
        prompt=clean_prompt,
        mode=mode,
        count=target_count,
        candidates=candidates,
        locked_items=locked,
    )
    if use_llm:
        ai_response = _call_ai_pack_response(
            request_payload,
            model=model,
            api_key=api_key,
            api_url=api_url,
            timeout=timeout,
            llm_client=llm_client,
        )
        source = "llm"
        resolved_model = model or os.environ.get("OPENAI_MODEL")
    else:
        ai_response = _heuristic_response(clean_prompt, mode, target_count, candidates)
        source = "heuristic"
        resolved_model = None

    pack = _pack_from_ai_response(
        ai_response,
        candidates=candidates,
        locked_items=locked,
        mode=mode,
        count=target_count,
        curation=curation,
    )
    assistant = {
        "source": source,
        "model": resolved_model,
        "prompt": clean_prompt,
        "candidate_count": len(candidates),
        "notes": str(ai_response.get("notes") or ""),
    }
    pack["ai_assistant"] = assistant
    return {
        "pack": pack,
        "assistant": assistant,
        "candidates": [_candidate_summary(record) for record in candidates[: min(20, len(candidates))]],
    }


def build_candidate_shortlist(
    records: list[dict[str, Any]],
    *,
    prompt: str,
    mode: str,
    limit: int = 80,
    curation: dict[str, Any] | None = None,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    terms = _terms(prompt)
    phrases = _phrases(prompt)
    excluded = exclude_ids or set()
    scored = []
    for record in records:
        trope_id = str(record.get("trope_id") or "")
        if not trope_id or trope_id in excluded:
            continue
        if int(record.get("example_count") or 0) <= 0:
            continue
        if should_exclude_trope(record, mode, curation):
            continue
        score = _candidate_score(record, terms=terms, phrases=phrases, mode=mode)
        if score <= 0:
            continue
        scored.append((score, record))

    scored.sort(key=lambda item: (-item[0], -int(item[1].get("example_count", 0)), item[1].get("display_name", "")))
    return _balanced_candidates(scored, terms=terms, phrases=phrases, limit=limit)


def _balanced_candidates(
    scored: list[tuple[float, dict[str, Any]]],
    *,
    terms: list[str],
    phrases: list[str],
    limit: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add(record: dict[str, Any]) -> bool:
        trope_id = str(record.get("trope_id") or "")
        if not trope_id or trope_id in seen_ids:
            return False
        selected.append(record)
        seen_ids.add(trope_id)
        return True

    for phrase in phrases:
        added = 0
        for _score, record in scored:
            if added >= 2:
                break
            if phrase in _name_text(record) and add(record):
                added += 1

    for term in terms:
        if _term_weight(term) < 2:
            continue
        added = 0
        for _score, record in scored:
            if added >= 1:
                break
            if term in _name_text(record) and add(record):
                added += 1

    for _score, record in scored:
        if len(selected) >= limit:
            break
        add(record)

    return selected[:limit]


def _call_ai_pack_response(
    request_payload: dict[str, Any],
    *,
    model: str | None,
    api_key: str | None,
    api_url: str,
    timeout: int,
    llm_client: LlmPackClient | None,
) -> dict[str, Any]:
    if llm_client:
        return llm_client(request_payload)

    resolved_model = model or os.environ.get("OPENAI_MODEL")
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not resolved_key and not resolved_model:
        raise ValueError("Set OPENAI_API_KEY and a model before using AI Build.")
    if not resolved_key:
        raise ValueError("Set OPENAI_API_KEY before using AI Build.")
    if not resolved_model:
        raise ValueError("Set a model in the UI or OPENAI_MODEL before using AI Build.")

    return call_structured_response(
        schema_name="trope_pack_builder",
        schema=AI_PACK_SCHEMA,
        system_prompt=(
            "You are building a trope pack for a fiction planning dashboard. "
            "Use only trope_id values from the supplied candidates. "
            "Return structured JSON only. Prefer specific story pressure over generic summary."
        ),
        user_payload=request_payload,
        model=resolved_model,
        api_key=resolved_key,
        api_url=api_url,
        timeout=timeout,
    )


def _request_payload(
    *,
    prompt: str,
    mode: str,
    count: int,
    candidates: list[dict[str, Any]],
    locked_items: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "user_prompt": prompt,
        "mode": mode,
        "target_count": count,
        "required_roles": ROLE_SEQUENCE,
        "locked_tropes": [_locked_summary(item) for item in locked_items],
        "candidate_tropes": [_candidate_summary(record) for record in candidates],
        "task": (
            "Select a balanced trope pack for the user brief. Keep locked tropes. "
            "Assign each selected trope one story role and write a concrete use_in_story line."
        ),
    }


def _candidate_summary(record: dict[str, Any]) -> dict[str, Any]:
    tags = effective_tags(record)
    return {
        "trope_id": record.get("trope_id"),
        "name": record.get("display_name") or record.get("name"),
        "description": preview(record.get("description", ""), 420),
        "example_count": record.get("example_count", 0),
        "work_count": record.get("work_count", 0),
        "media_counts": record.get("media_counts", {}),
        "narrative_roles": tags.get("narrative_roles", []),
        "genre_fit": tags.get("genre_fit", []),
        "emotional_flavors": tags.get("emotional_flavors", []),
        "overuse_risk": tags.get("overuse_risk"),
        "parody_potential": tags.get("parody_potential"),
        "inversion_potential": tags.get("inversion_potential"),
    }


def _locked_summary(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "trope_id": item.get("trope_id"),
        "name": item.get("name"),
        "role": item.get("role"),
        "use_in_story": item.get("use_in_story"),
    }


def _pack_from_ai_response(
    response: dict[str, Any],
    *,
    candidates: list[dict[str, Any]],
    locked_items: list[dict[str, Any]],
    mode: str,
    count: int,
    curation: dict[str, Any] | None,
) -> dict[str, Any]:
    by_id = {str(record.get("trope_id")): record for record in candidates}
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for locked in locked_items:
        item = _normalize_locked_item(locked)
        trope_id = str(item.get("trope_id") or "")
        if trope_id and trope_id not in seen_ids:
            selected.append(item)
            seen_ids.add(trope_id)

    for entry in response.get("selected_tropes", []):
        if len(selected) >= count:
            break
        if not isinstance(entry, dict):
            continue
        trope_id = str(entry.get("trope_id") or "")
        record = by_id.get(trope_id)
        if not record or trope_id in seen_ids:
            continue
        selected.append(_item_from_record(record, mode=mode, entry=entry))
        seen_ids.add(trope_id)

    fallback_response = _heuristic_response("", mode, count, candidates)
    for entry in fallback_response["selected_tropes"]:
        if len(selected) >= count:
            break
        record = by_id.get(str(entry.get("trope_id") or ""))
        if not record or str(record.get("trope_id")) in seen_ids:
            continue
        selected.append(_item_from_record(record, mode=mode, entry=entry))
        seen_ids.add(str(record.get("trope_id")))

    pack = build_pack_from_items(selected, mode=mode, curation=curation)
    for field in ["label", "author_note", "lore_prompt", "outline_constraints"]:
        value = response.get(field)
        if value:
            pack[field] = value
    pack["edited_tropes"] = selected
    pack["quality"] = evaluate_pack(pack, mode=mode)
    return pack


def _item_from_record(record: dict[str, Any], *, mode: str, entry: dict[str, Any]) -> dict[str, Any]:
    tags = effective_tags(record)
    role = _valid_role(str(entry.get("role") or ""), tags)
    name = str(record.get("display_name") or record.get("name") or record.get("trope_id"))
    use_in_story = str(entry.get("use_in_story") or "").strip() or _default_use_line(name, mode, role)
    return {
        "trope_id": record.get("trope_id"),
        "name": name,
        "example_count": record.get("example_count", 0),
        "work_count": record.get("work_count", 0),
        "genre_fit": tags.get("genre_fit", []),
        "emotional_flavors": tags.get("emotional_flavors", []),
        "overuse_risk": tags.get("overuse_risk"),
        "parody_potential": tags.get("parody_potential"),
        "inversion_potential": tags.get("inversion_potential"),
        "description_hint": preview(record.get("description", ""), 220),
        "use_in_story": use_in_story,
        "role": role,
        "locked": False,
        "ai_rationale": str(entry.get("rationale") or "").strip(),
    }


def _normalize_locked_item(item: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(item)
    normalized["locked"] = True
    normalized["role"] = _valid_role(str(normalized.get("role") or ""), {})
    normalized.setdefault("use_in_story", "")
    return normalized


def _heuristic_response(
    prompt: str,
    mode: str,
    count: int,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_names: set[str] = set()
    role_counts = {role: 0 for role in ROLE_SEQUENCE}
    for record in candidates:
        if len(selected) >= count:
            break
        trope_id = str(record.get("trope_id"))
        name = str(record.get("display_name") or record.get("name") or trope_id)
        canonical_name = _canonical_name(name)
        if trope_id in used_ids or canonical_name in used_names:
            continue
        tags = effective_tags(record)
        role = _least_used_role(tags, role_counts)
        role_counts[role] += 1
        selected.append(
            {
                "trope_id": trope_id,
                "role": role,
                "use_in_story": _default_use_line(name, mode, role),
                "rationale": "Local candidate score matched the brief and role balance.",
            }
        )
        used_ids.add(trope_id)
        used_names.add(canonical_name)

    label = f"AI Draft {MODE_LABELS[mode]}"
    return {
        "label": label,
        "author_note": (
            f"Draft a {mode} fantasy pack from the brief: {preview(prompt, 240) or 'local heuristic draft'}. "
            "Review each selected trope before using it as story scaffolding."
        ),
        "lore_prompt": "Use the selected tropes as story pressures with visible costs, institutions, and character incentives.",
        "outline_constraints": [
            "Each selected trope needs one concrete story job.",
            "Locked tropes remain fixed unless the author removes them.",
            "Revise any trope whose role or tone does not fit the brief.",
        ],
        "selected_tropes": selected,
        "notes": "Built without a live model using local search, tags, and role balance.",
    }


def _least_used_role(tags: dict[str, Any], role_counts: dict[str, int]) -> str:
    roles = [role for role in tags.get("narrative_roles", []) if role in ROLE_SEQUENCE]
    if not roles:
        roles = ROLE_SEQUENCE
    return sorted(roles, key=lambda role: (role_counts.get(role, 0), ROLE_SEQUENCE.index(role)))[0]


def _valid_role(role: str, tags: dict[str, Any]) -> str:
    normalized = role.strip().lower()
    if normalized in ROLE_SEQUENCE:
        return normalized
    roles = [value for value in tags.get("narrative_roles", []) if value in ROLE_SEQUENCE]
    return roles[0] if roles else "plot"


def _default_use_line(name: str, mode: str, role: str) -> str:
    role_label = role.replace("_", " ")
    if mode == "parody":
        return f"Use {name} to let the {role_label} layer create pressure and absurd incentives."
    if mode == "anti":
        return f"Use {name} in the {role_label} layer, then resolve it through cost and consequence."
    return f"Use {name} to shape the {role_label} layer through choices, obligations, and tradeoffs."


def _candidate_score(record: dict[str, Any], *, terms: list[str], phrases: list[str], mode: str) -> float:
    tags = effective_tags(record)
    name = str(record.get("display_name") or record.get("name") or "").lower()
    slug = str(record.get("slug") or "").lower()
    description = str(record.get("description") or "").lower()
    tag_text = " ".join(
        str(value)
        for values in [
            tags.get("narrative_roles", []),
            tags.get("genre_fit", []),
            tags.get("emotional_flavors", []),
        ]
        for value in values
    ).lower()
    text = f"{name} {slug} {description} {tag_text}"

    phrase_score = 0.0
    for phrase in phrases:
        if phrase in name or phrase in slug:
            phrase_score += 10.0
        elif phrase in description:
            phrase_score += 4.0
        elif phrase in tag_text:
            phrase_score += 2.0

    term_score = 0.0
    hit_strength = 0.0
    if terms:
        for term in terms:
            weight = _term_weight(term)
            if term in name or term in slug:
                term_score += 4.0 * weight
                hit_strength += weight
            elif term in text:
                term_score += 1.2 * weight
                hit_strength += weight
    else:
        term_score = 1.0

    examples = max(0, int(record.get("example_count") or 0))
    popularity = float(tags.get("popularity_score") or 0.0)
    score = phrase_score + term_score + (hit_strength * hit_strength * 1.2) + popularity + min(2.0, math.log1p(examples) / 4)

    genres = set(tags.get("genre_fit", []))
    if "fantasy" in genres:
        score += 1.2
    if record.get("media_counts", {}).get("literature", 0):
        score += 0.8

    if mode == "parody":
        score += float(tags.get("parody_potential") or 0.0) * 2
    elif mode == "anti":
        score += float(tags.get("inversion_potential") or 0.0) * 2
    else:
        if tags.get("overuse_risk") == "high":
            score -= 0.35
        score += len(set(tags.get("narrative_roles", [])) & {"plot", "character", "worldbuilding", "reveal"}) * 0.2
    return score


def _name_text(record: dict[str, Any]) -> str:
    return f"{record.get('display_name', '')} {record.get('name', '')} {record.get('slug', '')}".lower()


def _term_weight(term: str) -> float:
    high_value = {
        "artifact",
        "bloodline",
        "court",
        "curse",
        "dragon",
        "heir",
        "intrigue",
        "kingdom",
        "oracle",
        "prophecy",
        "queen",
        "quest",
        "ritual",
        "succession",
        "throne",
        "war",
    }
    broad = {
        "broken",
        "dark",
        "failed",
        "hidden",
        "secret",
        "tragic",
    }
    if term in high_value:
        return 2.4
    if term in broad:
        return 0.65
    return 1.0


def _phrases(prompt: str) -> list[str]:
    terms = _terms(prompt)
    return [f"{left} {right}" for left, right in zip(terms, terms[1:], strict=False)]


def _canonical_name(name: str) -> str:
    words = [word for word in re.split(r"[^a-z0-9]+", name.lower()) if word and word not in {"the", "a", "an"}]
    collapsed = "".join(words)
    if collapsed.endswith("s") and len(collapsed) > 4:
        collapsed = collapsed[:-1]
    return collapsed


def _terms(prompt: str) -> list[str]:
    stop_words = {
        "about",
        "after",
        "again",
        "and",
        "but",
        "for",
        "from",
        "fantasy",
        "into",
        "more",
        "novel",
        "pack",
        "story",
        "that",
        "the",
        "this",
        "with",
        "want",
        "what",
    }
    return [
        term
        for term in re.split(r"[^a-z0-9]+", prompt.lower())
        if len(term) > 2 and term not in stop_words
    ]
