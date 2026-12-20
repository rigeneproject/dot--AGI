"""I contratti tra harness e adattatori: contenuto, impronte, costi, varco degli strumenti."""
from __future__ import annotations

import hashlib
import unittest
from dataclasses import FrozenInstanceError

from dcek.contracts import (
    ActionContext, Classification, Cost, Observation, PermissionDenied, ToolGate, Validation, as_text,
    declared_cost, fingerprint, has_content,
)


class Texts(unittest.TestCase):
    def test_content_means_a_letter_or_a_digit(self):
        for value in ("a", "7", " è ", "--- x"):
            self.assertIs(has_content(value), True)
        for value in ("", " ", "\u200b", "...", "—", None, 7, ["a"]):
            self.assertIs(has_content(value), False)

    def test_a_fingerprint_is_the_sha256_of_the_utf8_text(self):
        self.assertEqual(fingerprint("perché"), hashlib.sha256("perché".encode("utf-8")).hexdigest())

    def test_text_is_kept_and_the_rest_becomes_readable_json(self):
        self.assertEqual(as_text("già testo"), "già testo")
        self.assertEqual(as_text({"a": "è"}), '{"a": "è"}')
        self.assertIn("object at", as_text(object()))


class Costs(unittest.TestCase):
    def test_nothing_costs_nothing(self):
        self.assertEqual((Cost(), Cost().tokens, Cost().eur_micro), (Cost(0, 0), 0, 0))

    def test_only_a_real_cost_is_believed(self):
        error = RuntimeError("guasto")
        self.assertEqual(declared_cost(error), Cost())
        error.cost = 12
        self.assertEqual(declared_cost(error), Cost())
        error.cost = Cost(12, 3)
        self.assertEqual(declared_cost(error), Cost(12, 3))

    def test_what_is_exchanged_cannot_be_changed_afterwards(self):
        gate = ToolGate((), {})
        for value in (Cost(), Observation("x"), Classification("GAP"), Validation("PASSED"),
                      ActionContext("m", (), 0, 1, 0, 0, gate)):
            with self.subTest(value=type(value).__name__), self.assertRaises(FrozenInstanceError):
                value.nuovo = 1


class Gate(unittest.TestCase):
    def test_each_granted_call_is_described(self):
        def read(nome):
            if nome == "Z":
                raise LookupError(nome)
            return {"testo": "è"} if nome == "J" else "scheda"
        gate = ToolGate(("leggi",), {"leggi": read})
        gate.call("leggi", nome="A")
        gate.call("leggi", nome="J")
        with self.assertRaises(LookupError):
            gate.call("leggi", nome="Z")
        with self.assertRaises(PermissionDenied) as caught:
            gate.call("scrivi")
        self.assertEqual(caught.exception.tool, "scrivi")
        self.assertEqual(str(caught.exception), "strumento non autorizzato: scrivi")
        self.assertEqual(gate.calls, ["leggi"] * 3)
        self.assertEqual(gate.log, [
            {"tool": "leggi", "args": {"nome": "A"}, "chars": 6, "sha256": fingerprint("scheda")},
            {"tool": "leggi", "args": {"nome": "J"}, "chars": 14, "sha256": fingerprint('{"testo": "è"}')},
            {"tool": "leggi", "args": {"nome": "Z"}, "error": "LookupError"},
        ])


if __name__ == "__main__":
    unittest.main()
