from unittest import TestCase

from trope_engine.ai_assistant import build_ai_pack, build_candidate_shortlist

SAMPLE_RECORDS = [
    {
        "trope_id": "t1",
        "name": "BrokenProphecy",
        "display_name": "Broken Prophecy",
        "slug": "broken-prophecy",
        "description": "A prophecy fails and forces a royal court to improvise.",
        "example_count": 120,
        "work_count": 90,
        "media_counts": {"literature": 60},
        "heuristic_tags": {
            "narrative_roles": ["plot", "reveal"],
            "genre_fit": ["fantasy"],
            "emotional_flavors": ["suspense"],
            "overuse_risk": "medium",
            "parody_potential": 0.5,
            "inversion_potential": 0.8,
            "popularity_score": 0.7,
        },
    },
    {
        "trope_id": "t2",
        "name": "SecretHeir",
        "display_name": "Secret Heir",
        "slug": "secret-heir",
        "description": "A hidden heir creates succession conflict.",
        "example_count": 80,
        "work_count": 65,
        "media_counts": {"literature": 40},
        "heuristic_tags": {
            "narrative_roles": ["character", "relationship"],
            "genre_fit": ["fantasy"],
            "emotional_flavors": ["dramatic"],
            "overuse_risk": "medium",
            "parody_potential": 0.4,
            "inversion_potential": 0.6,
            "popularity_score": 0.5,
        },
    },
    {
        "trope_id": "t3",
        "name": "AncientArtifact",
        "display_name": "Ancient Artifact",
        "slug": "ancient-artifact",
        "description": "An old magical artifact anchors the history of a kingdom.",
        "example_count": 70,
        "work_count": 55,
        "media_counts": {"literature": 35},
        "heuristic_tags": {
            "narrative_roles": ["worldbuilding"],
            "genre_fit": ["fantasy"],
            "emotional_flavors": ["awe"],
            "overuse_risk": "low",
            "parody_potential": 0.3,
            "inversion_potential": 0.4,
            "popularity_score": 0.4,
        },
    },
    {
        "trope_id": "t4",
        "name": "CostlyMercy",
        "display_name": "Costly Mercy",
        "slug": "costly-mercy",
        "description": "A merciful choice changes alliances and debts.",
        "example_count": 50,
        "work_count": 42,
        "media_counts": {"literature": 30},
        "heuristic_tags": {
            "narrative_roles": ["theme", "ending"],
            "genre_fit": ["fantasy"],
            "emotional_flavors": ["moral_pressure"],
            "overuse_risk": "low",
            "parody_potential": 0.2,
            "inversion_potential": 0.7,
            "popularity_score": 0.3,
        },
    },
]


class AiAssistantTests(TestCase):
    def test_candidate_shortlist_prefers_prompt_matches(self) -> None:
        candidates = build_candidate_shortlist(
            SAMPLE_RECORDS,
            prompt="court prophecy succession",
            mode="serious",
            limit=4,
        )
        self.assertEqual(candidates[0]["trope_id"], "t1")
        self.assertIn("t2", {candidate["trope_id"] for candidate in candidates})

    def test_heuristic_draft_builds_valid_pack_without_api_key(self) -> None:
        result = build_ai_pack(
            SAMPLE_RECORDS,
            prompt="tragic court fantasy with a failed prophecy and succession pressure",
            mode="serious",
            count=4,
            use_llm=False,
        )
        pack = result["pack"]
        self.assertEqual(result["assistant"]["source"], "heuristic")
        self.assertEqual(pack["trope_count"], 4)
        self.assertEqual(pack["quality"]["summary"]["errors"], 0)
        self.assertEqual(len(pack["edited_tropes"]), 4)

    def test_llm_response_selects_local_ids_and_preserves_locked_items(self) -> None:
        def fake_llm(payload: dict[str, object]) -> dict[str, object]:
            candidate_tropes = payload["candidate_tropes"]
            self.assertIsInstance(candidate_tropes, list)
            assert isinstance(candidate_tropes, list)
            candidate_ids = {
                item["trope_id"]
                for item in candidate_tropes
                if isinstance(item, dict)
            }
            self.assertIn("t1", candidate_ids)
            return {
                "label": "AI Court Intrigue Pack",
                "author_note": "Use succession pressure without making destiny easy.",
                "lore_prompt": "A court inherits a broken prophecy and a dangerous artifact.",
                "outline_constraints": ["Every trope must create a political cost."],
                "selected_tropes": [
                    {
                        "trope_id": "t1",
                        "role": "plot",
                        "use_in_story": "Let the failed prophecy force public improvisation.",
                        "rationale": "Directly matches the brief.",
                    },
                    {
                        "trope_id": "t3",
                        "role": "worldbuilding",
                        "use_in_story": "Make the artifact a legal claim, not just a weapon.",
                        "rationale": "Adds institutional pressure.",
                    },
                ],
                "notes": "Mocked response.",
            }

        result = build_ai_pack(
            SAMPLE_RECORDS,
            prompt="court intrigue around a broken prophecy",
            mode="serious",
            count=4,
            locked_items=[
                {
                    "trope_id": "t2",
                    "name": "Secret Heir",
                    "role": "character",
                    "genre_fit": ["fantasy"],
                    "locked": True,
                    "use_in_story": "Keep the hidden heir central.",
                }
            ],
            model="test-model",
            use_llm=True,
            llm_client=fake_llm,
        )
        items = result["pack"]["edited_tropes"]
        self.assertEqual(result["assistant"]["source"], "llm")
        self.assertEqual(items[0]["trope_id"], "t2")
        self.assertTrue(items[0]["locked"])
        self.assertIn("t1", {item["trope_id"] for item in items})
        self.assertTrue(any(item.get("ai_rationale") for item in items))
