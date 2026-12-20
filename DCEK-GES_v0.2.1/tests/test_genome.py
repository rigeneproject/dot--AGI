"""Il genoma è un vero parametro: validato, serializzabile, con impronta stabile."""
from __future__ import annotations

import json
import unittest
from dataclasses import replace

from dcek.genome import (
    Budget, Genome, GenomeError, Stage, default_genome, eur_to_micro, micro_to_eur,
)


class GenomeValidation(unittest.TestCase):
    def test_default_is_valid_and_round_trips(self):
        g = default_genome()
        again = Genome.from_dict(json.loads(json.dumps(g.to_dict())))
        self.assertEqual(again, g)
        self.assertEqual(again.digest(), g.digest())

    def test_digest_changes_with_any_limit(self):
        g = default_genome()
        self.assertNotEqual(replace(g, max_steps=9).digest(), g.digest())
        self.assertNotEqual(replace(g, capabilities=("leggi_scheda", "invia_messaggio")).digest(), g.digest())

    def test_invalid_genomes_cannot_exist(self):
        g = default_genome()
        bad = [
            dict(stages=()),
            dict(stages=(Stage("a"), Stage("a"))),
            dict(stages=(Stage("a"), Stage("b", 1))),                      # stadio finale non sempre richiesto
            dict(stages=(Stage("a"), Stage("b", 5), Stage("c"))),          # soglia irraggiungibile
            dict(stages=(Stage("a", 0, True), Stage("b", 0, True))),       # due riconciliazioni
            dict(stages=(Stage("verifica_campo"), Stage("z"))),            # nome in comune con una riparazione
            dict(repairs=("x", "x")),
            dict(max_steps=1),                                             # meno passi degli stadi obbligatori
            dict(max_steps=True),
            dict(max_caution=-1),
            dict(max_retries=1.5),
            dict(min_confidence=1.2),
            dict(min_confidence=float("nan")),
            dict(budget=Budget(tokens=10, reserve_tokens=11)),
            dict(budget=Budget(tokens=-1)),
            dict(capabilities=("a", "a")),
            dict(mission=""),
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(GenomeError):
                replace(g, **change)

    def test_unknown_or_missing_keys_are_rejected(self):
        data = default_genome().to_dict()
        with self.assertRaises(GenomeError):
            Genome.from_dict({**data, "max_stpes": 99})
        with self.assertRaises(GenomeError):
            Genome.from_dict({k: v for k, v in data.items() if k != "max_steps"})
        with self.assertRaises(GenomeError):
            Genome.from_dict({**data, "stages": [{"name": "a", "soglia": 1}]})
        with self.assertRaises(GenomeError):
            Genome.from_dict({**data, "budget": {"tokens": 1, "euro": 1}})

    def test_euro_amounts_are_exact_integers(self):
        self.assertEqual(eur_to_micro("0.50"), 500_000)
        self.assertEqual(eur_to_micro(0.1), 100_000)
        self.assertEqual(micro_to_eur(20_000), "0.020000")
        for bad in ("abc", "-1", "0.0000001", "nan", True):
            with self.subTest(bad=bad), self.assertRaises(GenomeError):
                eur_to_micro(bad)

    def test_reconciler_is_derived_from_stages(self):
        self.assertEqual(default_genome().reconciler, 1)
        g = Genome(target="t", mission="m", stages=(Stage("a"),), repairs=(), max_steps=1,
                   max_caution=0, max_retries=0)
        self.assertIsNone(g.reconciler)


if __name__ == "__main__":
    unittest.main()
