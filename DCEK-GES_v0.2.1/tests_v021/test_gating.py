"""Rilievi 1, 2 e 3: lacune, evidenze illeggibili e confidenze fuori scala."""
from __future__ import annotations

import types
import unittest

from dcek import gating
from dcek.contracts import Classification, Validation
from dcek.gating import resolve
from dcek.genome import default_genome
from dcek.properties import verify_gating

G = default_genome()  # soglia di confidenza 0.6
CLAIM = Classification("VERIFIED", 1.0)


class Admission(unittest.TestCase):
    def test_a_pass_with_something_missing_is_not_a_success(self):
        self.assertEqual(resolve(G, CLAIM, Validation("PASSED", ("prova",), ("manca Beta",))), "UNVERIFIED")
        self.assertEqual(resolve(G, CLAIM, Validation("PASSED", ("prova",), ("", "manca Beta"))), "UNVERIFIED")

    def test_an_empty_entry_is_not_a_gap(self):
        self.assertEqual(resolve(G, CLAIM, Validation("PASSED", ("prova",), ("", " \n"))), "VERIFIED")

    def test_a_gap_that_is_not_text_still_counts(self):
        self.assertEqual(resolve(G, CLAIM, Validation("PASSED", ("prova",), (None,))), "UNVERIFIED")

    def test_a_refutation_stays_a_refutation_with_or_without_gaps(self):
        self.assertEqual(resolve(G, CLAIM, Validation("REFUTED", (), ("manca Beta",))), "FAILED")

    def test_evidence_must_say_something(self):
        for item in ("", "  ", "\n\t", "\u200b", "\u00a0", "---", "«»", None, 7):
            with self.subTest(item=item):
                self.assertEqual(resolve(G, CLAIM, Validation("PASSED", (item,))), "UNVERIFIED")
                self.assertEqual(resolve(G, CLAIM, Validation("PASSED", (item, "prova"))), "VERIFIED")

    def test_a_confidence_outside_the_scale_is_an_error_not_a_certainty(self):
        for confidence in (1.0000001, 1.2, 95, 10**400, float("inf"), -0.1, float("-inf"), float("nan")):
            with self.subTest(confidence=str(confidence)[:12]):
                self.assertEqual(resolve(G, Classification("VERIFIED", confidence), Validation("PASSED", ("prova",))), "UNCLEAR")

    def test_both_ends_of_the_scale_are_valid(self):
        free = types.SimpleNamespace(min_confidence=0.0)
        for confidence in (0, 0.0, 1, 1.0):
            self.assertEqual(resolve(free, Classification("GAP", confidence), None), "GAP")

    def test_stopping_keeps_its_priority_whatever_the_confidence(self):
        for event in ("STOP", "PAUSE", "DENIED", "REFUSED"):
            for confidence in (1.2, -1, float("nan"), None):
                self.assertEqual(resolve(G, Classification(event, confidence), None), event)


class TheSpecificationSeesTheOldDefects(unittest.TestCase):
    """La griglia della 0.2 non conteneva questi casi. Quella nuova deve respingere le vecchie regole."""

    def rejected(self, resolver) -> bool:
        return not verify_gating(types.SimpleNamespace(resolve=resolver, admit=gating.admit)).ok

    def test_the_rules_in_use_are_accepted(self):
        self.assertFalse(self.rejected(resolve))

    def test_gaps_ignored(self):
        def old(g, c, v):
            return resolve(g, c, v and Validation(v.verdict, v.evidence))
        self.assertTrue(self.rejected(old))

    def test_blank_evidence_accepted(self):
        def old(g, c, v):
            return resolve(g, c, v and Validation(v.verdict, ("prova",) if v.evidence else (), v.gaps))
        self.assertTrue(self.rejected(old))

    def test_confidence_above_one_accepted(self):
        def old(g, c, v):
            high = isinstance(c.confidence, (int, float)) and c.confidence > 1
            return resolve(g, Classification(c.event, 1.0) if high else c, v)
        self.assertTrue(self.rejected(old))


if __name__ == "__main__":
    unittest.main()
