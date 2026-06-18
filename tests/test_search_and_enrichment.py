import json
import tempfile
from pathlib import Path
from unittest import TestCase

from trope_engine.curation import is_forced_include, should_exclude_trope
from trope_engine.enrichment import apply_enrichment
from trope_engine.generate import regenerate_pack
from trope_engine.llm import extract_structured_response
from trope_engine.quality import evaluate_pack
from trope_engine.search import related_tropes, search_tropes, summarize_record, top_tropes
from trope_engine.utils import write_jsonl


SAMPLE_RECORDS = [
    {
        "trope_id": "t1",
        "name": "ChosenOne",
        "display_name": "Chosen One",
        "slug": "chosen-one",
        "description": "A prophecy marks one hero for a difficult destiny.",
        "example_count": 100,
        "work_count": 90,
        "media_counts": {"literature": 50},
        "heuristic_tags": {
            "narrative_roles": ["character", "plot"],
            "genre_fit": ["fantasy"],
            "emotional_flavors": ["tragic"],
            "overuse_risk": "high",
            "parody_potential": 0.8,
            "inversion_potential": 0.9,
            "popularity_score": 0.7,
        },
        "top_cooccurring_tropes": [{"trope_id": "t2", "name": "Secret Heir", "shared_work_count": 12, "jaccard": 0.2}],
    },
    {
        "trope_id": "t2",
        "name": "SecretHeir",
        "display_name": "Secret Heir",
        "slug": "secret-heir",
        "description": "A hidden heir changes the politics of a kingdom.",
        "example_count": 40,
        "work_count": 38,
        "media_counts": {"literature": 30},
        "heuristic_tags": {
            "narrative_roles": ["reveal", "relationship"],
            "genre_fit": ["fantasy"],
            "emotional_flavors": ["suspense"],
            "overuse_risk": "medium",
            "parody_potential": 0.5,
            "inversion_potential": 0.7,
            "popularity_score": 0.4,
        },
        "top_cooccurring_tropes": [{"trope_id": "t1", "name": "Chosen One", "shared_work_count": 12, "jaccard": 0.2}],
    },
]


class SearchTests(TestCase):
    def test_search_filters_by_query_and_role(self) -> None:
        results = search_tropes(SAMPLE_RECORDS, query="prophecy", role="character", limit=5)
        self.assertEqual([record["trope_id"] for record in results], ["t1"])

    def test_related_tropes_returns_neighbors(self) -> None:
        result = related_tropes(SAMPLE_RECORDS, "Chosen One")
        self.assertEqual(result["trope"]["trope_id"], "t1")
        self.assertEqual(result["related"][0]["trope_id"], "t2")
        self.assertEqual(result["related"][0]["shared_work_count"], 12)

    def test_top_tropes_sorts_by_inversion(self) -> None:
        results = top_tropes(SAMPLE_RECORDS, genre="fantasy", sort="inversion", limit=2)
        self.assertEqual([record["trope_id"] for record in results], ["t1", "t2"])

    def test_summary_can_keep_full_description_for_detail_views(self) -> None:
        long_description = "A" * 320
        record = {**SAMPLE_RECORDS[0], "description": long_description}
        preview = summarize_record(record)
        detail = summarize_record(record, full_description=True)
        self.assertTrue(preview["description"].endswith("..."))
        self.assertEqual(detail["description"], long_description)


class CurationTests(TestCase):
    def test_curation_excludes_and_forces_ids(self) -> None:
        curation = {
            "global": {"exclude_terms": ["secret"], "include_trope_ids": ["t1"]},
            "modes": {"serious": {"exclude_terms": [], "include_trope_ids": []}},
        }
        self.assertTrue(should_exclude_trope(SAMPLE_RECORDS[1], "serious", curation))
        self.assertTrue(is_forced_include(SAMPLE_RECORDS[0], "serious", curation))


class EnrichmentTests(TestCase):
    def test_apply_enrichment_normalizes_llm_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.jsonl"
            output = Path(tmp) / "output.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "trope_id": "t1",
                        "llm_tags": {
                            "fantasy_story_fit": 1.5,
                            "novel_prompt_usefulness": "0.75",
                        },
                        "notes": "strong fantasy premise",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            summary = apply_enrichment(source, out_path=output)
            self.assertEqual(summary["enriched_tropes"], 1)
            rows = list(json.loads(line) for line in output.read_text(encoding="utf-8").splitlines())
            self.assertEqual(rows[0]["llm_tags"]["fantasy_story_fit"], 1.0)
            self.assertEqual(rows[0]["llm_tags"]["novel_prompt_usefulness"], 0.75)

    def test_write_jsonl_available_for_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "records.jsonl"
            count = write_jsonl(output, [{"a": 1}, {"a": 2}])
            self.assertEqual(count, 2)


class QualityTests(TestCase):
    def test_evaluate_pack_detects_duplicates_and_missing_roles(self) -> None:
        pack = {
            "mode": "serious",
            "edited_tropes": [
                {"trope_id": "t1", "name": "Chosen One", "role": "character", "genre_fit": ["fantasy"]},
                {"trope_id": "t1", "name": "The Chosen One", "role": "plot", "genre_fit": ["fantasy"]},
            ],
        }
        quality = evaluate_pack(pack)
        codes = {check["code"] for check in quality["checks"]}
        self.assertIn("duplicate_trope_ids", codes)
        self.assertIn("missing_role_coverage", codes)
        self.assertLess(quality["score"], 100)


class GenerationTests(TestCase):
    def test_regenerate_pack_preserves_locked_items(self) -> None:
        pack = regenerate_pack(
            SAMPLE_RECORDS,
            mode="serious",
            count=2,
            seed=3,
            locked_items=[
                {
                    "trope_id": "t2",
                    "name": "Secret Heir",
                    "role": "reveal",
                    "locked": True,
                    "use_in_story": "Keep this reveal.",
                }
            ],
        )
        items = [
            entry
            for entries in pack["trope_sections"].values()
            for entry in entries
        ]
        locked = [item for item in items if item.get("locked")]
        self.assertEqual(len(locked), 1)
        self.assertEqual(locked[0]["trope_id"], "t2")
        self.assertEqual(pack["trope_count"], 2)


class LlmParsingTests(TestCase):
    def test_extract_structured_response_from_output_text(self) -> None:
        response = {
            "output": [
                {
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({"trope_id": "t1", "llm_tags": {}, "notes": ""}),
                        }
                    ]
                }
            ]
        }
        parsed = extract_structured_response(response)
        self.assertEqual(parsed["trope_id"], "t1")
