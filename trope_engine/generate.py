from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .curation import (
    curation_summary,
    is_forced_include,
    load_curation,
    score_adjustment,
    should_exclude_trope,
)
from .quality import evaluate_pack
from .search import merge_enrichment
from .utils import iter_jsonl, preview, write_json

MODE_LABELS = {
    "serious": "Serious Masterwork",
    "parody": "Trope Singularity Parody",
    "anti": "Anti-Trope Fantasy",
}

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

EXCLUDED_DISPLAY_TERMS = [
    "acronym",
    "actor",
    "actress",
    "adaptation",
    "anime",
    "audience",
    "blooper",
    "broadcast",
    "cameo",
    "camera",
    "casting",
    "commercial",
    "continuity nod",
    "credits",
    "crotch",
    "dvd",
    "episode",
    "fanservice",
    "film",
    "franchise",
    "gameplay",
    "hollywood",
    "manga",
    "match cut",
    "movie",
    "opening",
    "older than feudalism",
    "panty",
    "poster",
    "prose",
    "remake",
    "remark",
    "rosie palms",
    "screen",
    "season",
    "sequel",
    "series",
    "shout out",
    "sci fi",
    "sex check",
    "soundtrack",
    "sound effect",
    "title",
    "trailer",
    "true story in my universe",
    "video game",
]

EXCLUDED_ANTI_DISPLAY_TERMS = [
    "cool versus awesome",
    "cool vs awesome",
]

SERIOUS_EXCLUDED_DISPLAY_TERMS = [
    "comic",
    "comedy",
    "gag",
    "joke",
    "parody",
    "satire",
    "wacky",
]

FANTASY_STORY_TERMS = [
    "ancient",
    "artifact",
    "battle",
    "bloodline",
    "castle",
    "chosen",
    "curse",
    "destiny",
    "dragon",
    "empire",
    "fate",
    "god",
    "heir",
    "king",
    "kingdom",
    "legend",
    "magic",
    "mentor",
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
    "sword",
    "throne",
    "villain",
    "war",
    "witch",
    "wizard",
]

SERIOUS_ANTI_DISPLAY_ALLOW_TERMS = [
    "angel",
    "apocalypse",
    "artifact",
    "battle",
    "blood",
    "bloodline",
    "chosen",
    "curse",
    "dark",
    "death",
    "destiny",
    "divine",
    "dragon",
    "dream",
    "dreaded",
    "eldritch",
    "emperor",
    "empire",
    "evil",
    "faerie",
    "fairy",
    "fantasy",
    "fate",
    "fighting",
    "future",
    "ghost",
    "god",
    "goddess",
    "heir",
    "king",
    "knight",
    "legend",
    "magic",
    "mentor",
    "monster",
    "myth",
    "oracle",
    "prophe",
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
    "zodiac",
]


def load_trope_stats(
    processed_dir: str | Path,
    *,
    enrichment_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    path = Path(processed_dir) / "trope_stats.jsonl"
    if not path.exists():
        raise FileNotFoundError("Run analytics before generating packs so trope_stats.jsonl exists.")
    records = list(iter_jsonl(path))
    if enrichment_path:
        merge_enrichment(records, enrichment_path)
    return records


def _tags(trope: dict[str, Any]) -> dict[str, Any]:
    return trope.get("heuristic_tags", {})


def _display_text(trope: dict[str, Any]) -> str:
    return f"{trope.get('display_name', '')} {trope.get('name', '')}".lower()


def _canonical_name(trope: dict[str, Any]) -> str:
    text = trope.get("display_name") or trope.get("name") or trope.get("trope_id", "")
    text = text.lower()
    text = text.replace(" versus ", " vs ")
    text = text.replace(" vs. ", " vs ")
    text = text.replace(" vs ", " v ")
    words = [word for word in text.replace("-", " ").split() if word not in {"the", "a", "an"}]
    collapsed = "".join(words)
    if collapsed.endswith("s") and len(collapsed) > 4:
        collapsed = collapsed[:-1]
    return collapsed


def _story_text(trope: dict[str, Any]) -> str:
    return f"{_display_text(trope)} {trope.get('description', '')[:1200]}".lower()


def _keyword_hits(text: str, keywords: list[str]) -> int:
    return sum(1 for keyword in keywords if keyword in text)


def _is_pack_candidate(trope: dict[str, Any], mode: str, curation: dict[str, Any] | None = None) -> bool:
    if trope.get("example_count", 0) <= 0:
        return False
    if should_exclude_trope(trope, mode, curation):
        return False

    display = _display_text(trope)
    if _keyword_hits(display, EXCLUDED_DISPLAY_TERMS):
        return False
    if mode == "serious" and _keyword_hits(display, SERIOUS_EXCLUDED_DISPLAY_TERMS):
        return False
    if mode == "anti" and _keyword_hits(display, EXCLUDED_ANTI_DISPLAY_TERMS):
        return False
    if mode in {"serious", "anti"} and not _keyword_hits(display, SERIOUS_ANTI_DISPLAY_ALLOW_TERMS):
        return False

    media_counts = trope.get("media_counts", {})
    if media_counts.get("literature", 0) <= 0:
        return False

    tags = _tags(trope)
    return not (
        mode == "serious"
        and (
            "comedy" in tags.get("genre_fit", [])
            or "comic" in tags.get("emotional_flavors", [])
        )
    )


def _mode_score(
    trope: dict[str, Any],
    mode: str,
    wanted_role: str | None = None,
    curation: dict[str, Any] | None = None,
) -> float:
    tags = _tags(trope)
    roles = set(tags.get("narrative_roles", []))
    genres = set(tags.get("genre_fit", []))
    flavors = set(tags.get("emotional_flavors", []))
    popularity = float(tags.get("popularity_score", 0.0))
    parody = float(tags.get("parody_potential", 0.0))
    inversion = float(tags.get("inversion_potential", 0.0))
    overuse = tags.get("overuse_risk", "low")

    score = popularity * 0.5
    media_counts = trope.get("media_counts", {})
    total_media_examples = sum(media_counts.values())
    if total_media_examples:
        score += (media_counts.get("literature", 0) / total_media_examples) * 0.18

    fantasy_hits = _keyword_hits(_story_text(trope), FANTASY_STORY_TERMS)
    score += min(0.36, fantasy_hits * 0.055)

    if "fantasy" in genres:
        score += 0.38
    elif "adventure" in genres or "general" in genres:
        score += 0.12
    if wanted_role and wanted_role in roles:
        score += 0.28

    if mode == "serious":
        if overuse == "high":
            score -= 0.12
        if flavors & {"tragic", "triumphant", "awe", "suspense", "moral_pressure"}:
            score += 0.16
    elif mode == "parody":
        score += parody * 0.42
        if overuse == "high":
            score += 0.18
        if "comic" in flavors:
            score += 0.16
    elif mode == "anti":
        score += inversion * 0.45
        if overuse in {"medium", "high"}:
            score += 0.14
        if roles & {"reveal", "ending", "character", "plot"}:
            score += 0.12
    return score + score_adjustment(trope, mode, curation)


def select_tropes(
    tropes: list[dict[str, Any]],
    *,
    mode: str,
    count: int = 16,
    seed: int = 7,
    curation: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates = [trope for trope in tropes if _is_pack_candidate(trope, mode, curation)]
    if not candidates:
        candidates = [trope for trope in tropes if trope.get("example_count", 0) > 0]
    rng.shuffle(candidates)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_keys: set[str] = set()
    role_counts: Counter[str] = Counter()

    def pick_for_role(role: str | None) -> dict[str, Any] | None:
        scored = []
        for trope in candidates:
            trope_id = trope["trope_id"]
            if trope_id in selected_ids:
                continue
            if _canonical_name(trope) in selected_keys:
                continue
            tags = _tags(trope)
            roles = tags.get("narrative_roles", [])
            if role and role not in roles:
                continue
            balance_penalty = sum(role_counts[existing_role] for existing_role in roles) * 0.14
            neighbor_bonus = 0.0
            selected_neighbor_ids = selected_ids
            for neighbor in trope.get("top_cooccurring_tropes", []):
                if neighbor["trope_id"] in selected_neighbor_ids:
                    neighbor_bonus += min(0.12, neighbor.get("jaccard", 0.0) * 3)
            scored.append((_mode_score(trope, mode, role, curation) + neighbor_bonus - balance_penalty, trope))
        if not scored:
            return None
        scored.sort(key=lambda item: (-item[0], item[1]["display_name"]))
        return scored[0][1]

    forced = [trope for trope in candidates if is_forced_include(trope, mode, curation)]
    forced.sort(key=lambda trope: (-_mode_score(trope, mode, curation=curation), trope["display_name"]))
    for trope in forced[:count]:
        chosen = dict(trope)
        roles = _tags(chosen).get("narrative_roles", [])
        chosen["_assigned_role"] = roles[0] if roles else "plot"
        selected.append(chosen)
        selected_ids.add(trope["trope_id"])
        selected_keys.add(_canonical_name(trope))
        for role_name in roles:
            role_counts[role_name] += 1

    while len(selected) < count:
        role = ROLE_SEQUENCE[len(selected) % len(ROLE_SEQUENCE)]
        picked_trope = pick_for_role(role) or pick_for_role(None)
        if picked_trope is None:
            break
        chosen = dict(picked_trope)
        roles = _tags(chosen).get("narrative_roles", [])
        chosen["_assigned_role"] = role if role in roles else (roles[0] if roles else "plot")
        selected.append(chosen)
        selected_ids.add(picked_trope["trope_id"])
        selected_keys.add(_canonical_name(picked_trope))
        for role_name in _tags(chosen).get("narrative_roles", []):
            role_counts[role_name] += 1

    return selected


def build_pack(
    tropes: list[dict[str, Any]],
    *,
    mode: str,
    count: int = 16,
    seed: int = 7,
    curation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mode not in MODE_LABELS:
        raise ValueError(f"Unknown mode: {mode}")
    selected = select_tropes(tropes, mode=mode, count=count, seed=seed, curation=curation)
    pack = build_pack_from_items(selected, mode=mode, curation=curation)
    pack["quality"] = evaluate_pack(pack, mode=mode)
    return pack


def build_pack_from_items(
    items: list[dict[str, Any]],
    *,
    mode: str,
    curation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sections: dict[str, list[dict[str, Any]]] = defaultdict(list)

    normalized_items: list[dict[str, Any]] = []
    for trope in items:
        tags = _tags(trope)
        primary_role = trope.get("role") or trope.get("_assigned_role") or tags.get("narrative_roles", ["plot"])[0]
        if "name" in trope and "display_name" not in trope:
            item = {
                "trope_id": trope.get("trope_id"),
                "name": trope.get("name"),
                "example_count": trope.get("example_count", 0),
                "work_count": trope.get("work_count", 0),
                "genre_fit": trope.get("genre_fit", []),
                "emotional_flavors": trope.get("emotional_flavors", []),
                "overuse_risk": trope.get("overuse_risk"),
                "parody_potential": trope.get("parody_potential"),
                "inversion_potential": trope.get("inversion_potential"),
                "description_hint": trope.get("description_hint", ""),
                "use_in_story": trope.get("use_in_story") or _story_use_line(trope, mode, primary_role),
                "locked": bool(trope.get("locked", False)),
            }
        else:
            item = {
                "trope_id": trope["trope_id"],
                "name": trope["display_name"],
                "example_count": trope["example_count"],
                "work_count": trope["work_count"],
                "genre_fit": tags.get("genre_fit", []),
                "emotional_flavors": tags.get("emotional_flavors", []),
                "overuse_risk": tags.get("overuse_risk"),
                "parody_potential": tags.get("parody_potential"),
                "inversion_potential": tags.get("inversion_potential"),
                "description_hint": preview(trope.get("description", ""), limit=220),
                "use_in_story": _story_use_line(trope, mode, primary_role),
                "locked": bool(trope.get("locked", False)),
            }
        item["role"] = primary_role
        normalized_items.append(item)
        sections[primary_role].append(
            {key: value for key, value in item.items() if key != "role"}
        )

    pack = {
        "mode": mode,
        "label": MODE_LABELS[mode],
        "genre": "fantasy",
        "trope_count": len(normalized_items),
        "selection_strategy": "Balanced heuristic selection from frequency, fantasy fit, narrative role coverage, co-occurrence neighbors, and optional curation config.",
        "curation": curation_summary(curation, mode),
        "author_note": _author_note(mode, normalized_items),
        "lore_prompt": _lore_prompt(mode, normalized_items),
        "outline_constraints": _constraints(mode, normalized_items),
        "trope_sections": {role: sections[role] for role in ROLE_SEQUENCE if role in sections},
    }
    pack["quality"] = evaluate_pack(pack, mode=mode)
    return pack


def regenerate_pack(
    tropes: list[dict[str, Any]],
    *,
    mode: str,
    count: int,
    seed: int,
    locked_items: list[dict[str, Any]],
    curation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_id = {trope["trope_id"]: trope for trope in tropes}
    locked: list[dict[str, Any]] = []
    locked_ids: set[str] = set()
    for item in locked_items:
        trope_id = str(item.get("trope_id", ""))
        if not trope_id or trope_id in locked_ids:
            continue
        source = dict(by_id.get(trope_id, {}))
        source.update({key: value for key, value in item.items() if value is not None})
        source["locked"] = True
        locked.append(source)
        locked_ids.add(trope_id)

    remaining = max(0, count - len(locked))
    available = [trope for trope in tropes if trope.get("trope_id") not in locked_ids]
    fillers = select_tropes(available, mode=mode, count=remaining, seed=seed, curation=curation)
    for filler in fillers:
        filler["locked"] = False
    return build_pack_from_items(locked + fillers, mode=mode, curation=curation)


def _story_use_line(trope: dict[str, Any], mode: str, role: str) -> str:
    name = trope.get("display_name") or trope.get("name") or trope.get("trope_id", "This trope")
    role_label = role.replace("_", " ")
    if mode == "serious":
        return f"Use {name} to shape the {role_label} layer; it should change choices, costs, and alliances instead of sitting in the background."
    if mode == "parody":
        return f"Let {name} operate sincerely, then expose the absurd incentives it creates for the cast and institutions."
    return f"Set up {name} clearly in the {role_label} layer, then resolve it through consequence, competence, or emotional realism rather than the expected shortcut."


def _author_note(mode: str, selected: list[dict[str, Any]]) -> str:
    names = ", ".join(_item_name(trope) for trope in selected[:6])
    if mode == "serious":
        return (
            "Write a serious fantasy novel that layers familiar narrative machinery without letting it feel like a checklist. "
            f"Core pressures include {names}. Every trope must create obligations, tradeoffs, and consequences."
        )
    if mode == "parody":
        return (
            "Write a fantasy parody where the world treats trope logic as a real social force. "
            f"Use {names} as recurring pressure points, but keep stakes real enough that jokes have consequences."
        )
    return (
        "Write an anti-trope fantasy that establishes recognizable expectations and then pays them off through realistic costs, politics, and character agency. "
        f"Use {names} as promises to interrogate rather than promises to fulfill."
    )


def _lore_prompt(mode: str, selected: list[dict[str, Any]]) -> str:
    world_terms = [_item_name(trope) for trope in selected if _has_role(trope, "worldbuilding")]
    character_terms = [_item_name(trope) for trope in selected if _has_role(trope, "character")]
    plot_terms = [_item_name(trope) for trope in selected if _has_role(trope, "plot")]

    world_line = ", ".join(world_terms[:4]) or "old magic, unstable borders, and inherited institutions"
    character_line = ", ".join(character_terms[:4]) or "rivals, mentors, heirs, and outsiders"
    plot_line = ", ".join(plot_terms[:4]) or "a quest, a false solution, and a costly revelation"

    if mode == "parody":
        stance = "The setting knows genre patterns exist, but people still need food, legitimacy, safety, and love."
    elif mode == "anti":
        stance = "The setting punishes lazy narrative assumptions and rewards attention to logistics, incentives, and grief."
    else:
        stance = "The setting treats mythic patterns as history, politics, and religion rather than as abstract destiny."

    return (
        f"World: build around {world_line}. Cast: focus on {character_line}. Plot engine: drive events through {plot_line}. "
        f"{stance}"
    )


def _constraints(mode: str, selected: list[dict[str, Any]]) -> list[str]:
    constraints = [
        "Assign each selected trope one clear story job: pressure, temptation, reveal, cost, or payoff.",
        "Do not introduce a trope unless at least one character wants something concrete because of it.",
        "Keep fantasy logistics visible: travel, law, succession, money, food, reputation, and institutions matter.",
    ]
    if mode == "serious":
        constraints.extend(
            [
                "Avoid winking at the audience; make even familiar tropes emotionally specific.",
                "Let at least three trope payoffs collide so the ending feels earned rather than enumerated.",
            ]
        )
    elif mode == "parody":
        constraints.extend(
            [
                "Make the joke come from consequences, not from characters naming the trope.",
                "Let one absurd trope create a genuinely moving problem before it resolves.",
            ]
        )
    else:
        constraints.extend(
            [
                "Make each inversion more costly than the expected trope resolution would have been.",
                "Do not subvert randomly; the anti-trope answer must reveal a sharper truth about the world.",
            ]
        )
    return constraints


def _item_name(trope: dict[str, Any]) -> str:
    return str(trope.get("display_name") or trope.get("name") or trope.get("trope_id", "Unknown Trope"))


def _has_role(trope: dict[str, Any], role: str) -> bool:
    if trope.get("role") == role or trope.get("_assigned_role") == role:
        return True
    return role in _tags(trope).get("narrative_roles", [])


def write_pack_markdown(path: str | Path, pack: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {pack['label']}",
        "",
        f"Mode: `{pack['mode']}`",
        f"Genre: `{pack['genre']}`",
        "",
        "## Author Note",
        "",
        pack["author_note"],
        "",
        "## Lore Prompt",
        "",
        pack["lore_prompt"],
        "",
        "## Outline Constraints",
        "",
    ]
    for constraint in pack["outline_constraints"]:
        lines.append(f"- {constraint}")
    lines.extend(["", "## Selected Tropes", ""])
    for role, items in pack["trope_sections"].items():
        lines.extend([f"### {role.replace('_', ' ').title()}", ""])
        for item in items:
            lines.append(f"- **{item['name']}** ({item['overuse_risk']} overuse risk): {item['use_in_story']}")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_pack_files(
    processed_dir: str | Path = "data/processed",
    *,
    mode: str,
    count: int = 16,
    seed: int = 7,
    out_json: str | Path | None = None,
    out_markdown: str | Path | None = None,
    curation_path: str | Path | None = None,
    enrichment_path: str | Path | None = None,
) -> dict[str, Any]:
    directory = Path(processed_dir)
    tropes = load_trope_stats(directory, enrichment_path=enrichment_path)
    curation = load_curation(curation_path)
    pack = build_pack(tropes, mode=mode, count=count, seed=seed, curation=curation)
    pack_dir = directory / "packs"
    json_path = Path(out_json) if out_json else pack_dir / f"{mode}_pack.json"
    markdown_path = Path(out_markdown) if out_markdown else pack_dir / f"{mode}_pack.md"
    write_json(json_path, pack)
    write_pack_markdown(markdown_path, pack)
    pack["outputs"] = {
        "json": str(json_path),
        "markdown": str(markdown_path),
    }
    return pack
