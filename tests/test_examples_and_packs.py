import json
import tempfile
from pathlib import Path
from unittest import TestCase

from trope_engine.examples import build_examples_index, examples_index_metadata, find_examples
from trope_engine.packs import list_saved_packs, load_saved_pack
from trope_engine.quality import evaluate_pack
from trope_engine.utils import write_json, write_jsonl


class ExampleIndexTests(TestCase):
    def test_find_examples_uses_sqlite_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            processed_dir = Path(tmp)
            write_jsonl(
                processed_dir / "examples.jsonl",
                [
                    {
                        "example_id": "e1",
                        "media": "literature",
                        "work_id": "w1",
                        "work_display_title": "Book One",
                        "trope_id": "t1",
                        "trope_display_name": "Chosen One",
                        "example_text": "A prophecy marks a hero.",
                    },
                    {
                        "example_id": "e2",
                        "media": "film",
                        "work_id": "w2",
                        "work_display_title": "Film One",
                        "trope_id": "t1",
                        "trope_display_name": "Chosen One",
                        "example_text": "The hero refuses the call.",
                    },
                    {
                        "example_id": "e3",
                        "media": "literature",
                        "work_id": "w3",
                        "work_display_title": "Book Two",
                        "trope_id": "t2",
                        "trope_display_name": "Secret Heir",
                        "example_text": "A hidden heir changes succession.",
                    },
                ],
            )

            summary = build_examples_index(processed_dir, max_examples_per_trope=2)
            self.assertEqual(summary["indexed_rows"], 3)
            self.assertEqual(summary["indexed_tropes"], 2)
            self.assertEqual(examples_index_metadata(processed_dir)["schema_version"], "1")

            result = find_examples(
                processed_dir,
                "t1",
                records=[
                    {
                        "trope_id": "t1",
                        "display_name": "Chosen One",
                        "name": "ChosenOne",
                        "example_count": 2,
                    }
                ],
                limit=2,
            )
            self.assertEqual(result["source"], "index")
            self.assertEqual([example["work_title"] for example in result["examples"]], ["Book One", "Film One"])


class SavedPackTests(TestCase):
    def test_saved_pack_list_and_load_are_scoped_to_packs_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            processed_dir = Path(tmp)
            pack_path = processed_dir / "packs" / "custom" / "draft.json"
            write_json(
                pack_path,
                {
                    "label": "Draft Pack",
                    "mode": "serious",
                    "trope_count": 1,
                    "edited_tropes": [{"trope_id": "t1", "name": "Chosen One"}],
                },
            )

            packs = list_saved_packs(processed_dir)
            self.assertEqual(packs[0]["id"], "custom/draft")
            self.assertEqual(packs[0]["kind"], "custom")
            self.assertEqual(load_saved_pack(processed_dir, "custom/draft")["label"], "Draft Pack")

            with self.assertRaises(ValueError):
                load_saved_pack(processed_dir, "../draft")


class GoldenPackTests(TestCase):
    def test_golden_serious_pack_stays_clean(self) -> None:
        fixture = Path(__file__).with_name("fixtures") / "packs" / "golden_serious_pack.json"
        pack = json.loads(fixture.read_text(encoding="utf-8"))
        quality = evaluate_pack(pack, mode="serious")
        self.assertGreaterEqual(quality["score"], 95)
        self.assertEqual(quality["summary"]["errors"], 0)
        self.assertEqual(quality["summary"]["warnings"], 0)
