from __future__ import annotations

import math
from collections.abc import Iterable

from .utils import clean_text, split_camel

NARRATIVE_ROLE_KEYWORDS = {
    "character": [
        "hero",
        "villain",
        "mentor",
        "rival",
        "heir",
        "orphan",
        "chosen",
        "protagonist",
        "sidekick",
        "anti hero",
        "leader",
        "warrior",
        "king",
        "queen",
        "princess",
        "prince",
        "wizard",
        "witch",
        "monster",
    ],
    "relationship": [
        "love",
        "romance",
        "marry",
        "marriage",
        "friend",
        "family",
        "sibling",
        "father",
        "mother",
        "daughter",
        "son",
        "betrayal",
        "enemy",
        "ally",
        "rivalry",
        "bond",
    ],
    "plot": [
        "quest",
        "journey",
        "escape",
        "rescue",
        "revenge",
        "betray",
        "conspiracy",
        "war",
        "battle",
        "prophecy",
        "mission",
        "hunt",
        "chase",
        "plan",
        "scheme",
    ],
    "worldbuilding": [
        "kingdom",
        "empire",
        "realm",
        "city",
        "village",
        "magic",
        "spell",
        "dragon",
        "demon",
        "god",
        "goddess",
        "curse",
        "artifact",
        "sword",
        "castle",
        "school",
        "guild",
        "race",
        "species",
    ],
    "theme": [
        "fate",
        "destiny",
        "justice",
        "freedom",
        "sacrifice",
        "corruption",
        "power",
        "faith",
        "redemption",
        "honor",
        "truth",
        "mercy",
        "memory",
        "identity",
    ],
    "scene": [
        "duel",
        "battle",
        "wedding",
        "funeral",
        "banquet",
        "trial",
        "speech",
        "dream",
        "training",
        "arrival",
        "departure",
        "escape",
    ],
    "reveal": [
        "secret",
        "hidden",
        "reveal",
        "twist",
        "identity",
        "mask",
        "truth",
        "betrayal",
        "unknown",
        "mystery",
        "discover",
    ],
    "ending": [
        "ending",
        "final",
        "finale",
        "climax",
        "victory",
        "defeat",
        "death",
        "sacrifice",
        "epilogue",
        "return",
        "last",
    ],
}

GENRE_KEYWORDS = {
    "fantasy": [
        "magic",
        "wizard",
        "witch",
        "dragon",
        "kingdom",
        "realm",
        "prophecy",
        "curse",
        "sword",
        "demon",
        "god",
        "goddess",
        "monster",
        "elf",
        "fairy",
        "myth",
        "artifact",
        "spell",
        "castle",
        "bloodline",
    ],
    "romance": ["love", "romance", "kiss", "marriage", "wedding", "lover", "date", "crush"],
    "horror": ["horror", "ghost", "undead", "monster", "killer", "blood", "curse", "haunt", "demon"],
    "science_fiction": ["robot", "alien", "space", "future", "planet", "technology", "clone", "cyber"],
    "mystery": ["mystery", "detective", "secret", "clue", "murder", "investigation", "reveal"],
    "adventure": ["quest", "journey", "treasure", "island", "escape", "rescue", "explore"],
    "comedy": ["comedy", "comic", "joke", "funny", "parody", "satire", "absurd", "wacky"],
}

EMOTIONAL_FLAVOR_KEYWORDS = {
    "tragic": ["tragic", "death", "loss", "grief", "sacrifice", "doomed", "betrayal"],
    "triumphant": ["victory", "triumph", "heroic", "save", "rescue", "courage", "honor"],
    "uncanny": ["strange", "weird", "creepy", "ghost", "monster", "dream", "unnatural"],
    "comic": ["comic", "comedy", "joke", "funny", "parody", "satire", "wacky", "absurd"],
    "romantic": ["love", "romance", "kiss", "wedding", "lover", "heart"],
    "awe": ["wonder", "epic", "legend", "myth", "god", "dragon", "magic", "ancient"],
    "suspense": ["secret", "mystery", "chase", "danger", "trap", "threat", "betrayal"],
    "moral_pressure": ["justice", "mercy", "guilt", "honor", "duty", "choice", "corruption"],
}

OVERUSED_SIGNAL_WORDS = [
    "chosen",
    "prophecy",
    "love triangle",
    "dark lord",
    "mentor",
    "orphan",
    "destiny",
    "bloodline",
    "secret heir",
]

INVERSION_SIGNAL_WORDS = [
    "chosen",
    "prophecy",
    "secret",
    "destiny",
    "villain",
    "hero",
    "mentor",
    "king",
    "queen",
    "betrayal",
    "true",
    "false",
    "death",
]

META_COMIC_WORDS = ["trope", "parody", "satire", "genre", "cliche", "subvert", "lampshade"]


def _keyword_score(text: str, keywords: Iterable[str]) -> int:
    return sum(1 for keyword in keywords if keyword in text)


def _ranked_labels(text: str, keyword_map: dict[str, list[str]], limit: int = 3) -> list[str]:
    scored = [
        (label, _keyword_score(text, keywords))
        for label, keywords in keyword_map.items()
    ]
    scored = [(label, score) for label, score in scored if score > 0]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [label for label, _score in scored[:limit]]


def _score_to_risk(score: float, has_overused_word: bool) -> str:
    if score >= 0.72 or (score >= 0.55 and has_overused_word):
        return "high"
    if score >= 0.34 or has_overused_word:
        return "medium"
    return "low"


def tag_trope(
    name: str,
    description: str = "",
    *,
    example_count: int = 0,
    work_count: int = 0,
    max_example_count: int = 0,
) -> dict[str, object]:
    readable_name = split_camel(name).lower()
    text = clean_text(f"{readable_name} {description}").lower()

    roles = _ranked_labels(text, NARRATIVE_ROLE_KEYWORDS)
    if not roles:
        roles = ["plot"]

    genres = _ranked_labels(text, GENRE_KEYWORDS)
    if not genres:
        genres = ["general"]

    flavors = _ranked_labels(text, EMOTIONAL_FLAVOR_KEYWORDS)
    if not flavors:
        flavors = ["dramatic"]

    if max_example_count > 0:
        popularity_score = math.log(example_count + 1) / math.log(max_example_count + 1)
    else:
        popularity_score = 0.0
    popularity_score = max(0.0, min(1.0, popularity_score))

    has_overused_word = _keyword_score(text, OVERUSED_SIGNAL_WORDS) > 0
    has_inversion_word = _keyword_score(text, INVERSION_SIGNAL_WORDS) > 0
    has_meta_word = _keyword_score(text, META_COMIC_WORDS) > 0

    overuse_risk = _score_to_risk(popularity_score, has_overused_word)

    role_bonus = 0.16 if any(role in roles for role in ["plot", "character", "relationship", "reveal", "ending"]) else 0
    comic_bonus = 0.2 if "comic" in flavors or "comedy" in genres or has_meta_word else 0
    parody_potential = min(1.0, 0.18 + popularity_score * 0.46 + comic_bonus + (0.12 if overuse_risk == "high" else 0))
    inversion_potential = min(1.0, 0.2 + popularity_score * 0.38 + role_bonus + (0.18 if has_inversion_word else 0))

    return {
        "narrative_roles": roles,
        "genre_fit": genres,
        "emotional_flavors": flavors,
        "overuse_risk": overuse_risk,
        "parody_potential": round(parody_potential, 3),
        "inversion_potential": round(inversion_potential, 3),
        "popularity_score": round(popularity_score, 3),
        "work_count": work_count,
        "example_count": example_count,
    }
