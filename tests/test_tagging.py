from unittest import TestCase

from trope_engine.tagging import tag_trope
from trope_engine.utils import slugify, split_camel


class UtilityTests(TestCase):
    def test_split_camel(self) -> None:
        self.assertEqual(split_camel("SecretRoyalBloodline"), "Secret Royal Bloodline")

    def test_slugify(self) -> None:
        self.assertEqual(slugify("SecretRoyalBloodline"), "secret-royal-bloodline")


class TaggingTests(TestCase):
    def test_fantasy_character_tags(self) -> None:
        tags = tag_trope(
            "SecretRoyalBloodline",
            "A hidden heir discovers their magical kingdom expects them to take the throne.",
            example_count=100,
            max_example_count=200,
        )
        self.assertIn("character", tags["narrative_roles"])
        self.assertIn("fantasy", tags["genre_fit"])
        self.assertIn(tags["overuse_risk"], {"medium", "high"})

    def test_parody_and_inversion_scores_are_present(self) -> None:
        tags = tag_trope(
            "ChosenOne",
            "A prophecy says one hero has a destiny to defeat the dark lord.",
            example_count=1000,
            max_example_count=1000,
        )
        self.assertGreaterEqual(tags["parody_potential"], 0.5)
        self.assertGreaterEqual(tags["inversion_potential"], 0.5)
