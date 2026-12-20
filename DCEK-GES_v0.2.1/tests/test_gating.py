"""Che cosa autorizza un VERIFIED, e chi può emettere quale evento."""
from __future__ import annotations

import types
import unittest

from dcek import gating
from dcek.contracts import Classification, Cost, PermissionDenied, ToolGate, Validation
from dcek.gating import Channel, admit, resolve
from dcek.genome import default_genome
from dcek.properties import verify_gating


class GatingRules(unittest.TestCase):
    def setUp(self):
        self.g = default_genome()  # soglia di confidenza 0.6

    def test_rules_hold_on_the_whole_grid(self):
        report = verify_gating()
        self.assertEqual(report.failures, [])
        self.assertGreater(report.stats["checks"], 1000)

    def test_a_claim_needs_independent_confirmation_with_evidence(self):
        claim = Classification("VERIFIED", 0.99)
        self.assertEqual(resolve(self.g, claim, None), "UNVERIFIED")
        self.assertEqual(resolve(self.g, claim, Validation("NOT_PROVEN", ("x",))), "UNVERIFIED")
        self.assertEqual(resolve(self.g, claim, Validation("PASSED", ())), "UNVERIFIED")
        self.assertEqual(resolve(self.g, claim, Validation("REFUTED", ())), "FAILED")
        self.assertEqual(resolve(self.g, claim, Validation("PASSED", ("x",))), "VERIFIED")

    def test_stop_and_denial_are_never_downgraded(self):
        for event in ("STOP", "PAUSE", "DENIED", "REFUSED"):
            self.assertEqual(resolve(self.g, Classification(event, 0.01), None), event)

    def test_low_or_meaningless_confidence_goes_to_review(self):
        for confidence in (0.59, float("nan"), None, "alta", True):
            self.assertEqual(resolve(self.g, Classification("GAP", confidence), None), "UNCLEAR")

    def test_the_environment_cannot_resume_or_invent_events(self):
        self.assertEqual(admit(Channel.ENV, "RESUME"), "UNKNOWN")
        self.assertEqual(admit(Channel.ENV, "EXHAUSTED"), "UNKNOWN")
        self.assertEqual(admit(Channel.OPERATOR, "RESUME"), "RESUME")
        self.assertEqual(admit(Channel.OPERATOR, "VERIFIED"), "UNKNOWN")
        self.assertEqual(resolve(self.g, Classification("RESUME", 1.0), None), "UNKNOWN")

    def test_the_grid_detects_a_planted_defect(self):
        def lenient(genome, classification, validation):
            out = resolve(genome, classification, validation)
            return "VERIFIED" if out == "UNVERIFIED" and validation is not None else out
        bad = types.SimpleNamespace(resolve=lenient, admit=gating.admit)
        self.assertFalse(verify_gating(bad).ok)


class Contracts(unittest.TestCase):
    def test_costs_cannot_be_negative_or_fractional(self):
        for bad in (dict(tokens=-1), dict(eur_micro=-5), dict(tokens=1.5), dict(tokens=True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Cost(**bad)
        self.assertEqual(Cost(1, 2) + Cost(3, 4), Cost(4, 6))

    def test_gate_grants_only_declared_capabilities(self):
        called = []
        gate = ToolGate(("leggi",), {"leggi": lambda **kw: called.append(kw) or "ok", "scrivi": lambda **kw: "mai"})
        self.assertEqual(gate.call("leggi", nome="A"), "ok")
        with self.assertRaises(PermissionDenied):
            gate.call("scrivi")
        with self.assertRaises(PermissionDenied):
            gate.call("inesistente")
        self.assertEqual(called, [{"nome": "A"}])
        self.assertEqual(gate.calls, ["leggi"])


if __name__ == "__main__":
    unittest.main()
