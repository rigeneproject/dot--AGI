"""La riga di comando con le regole nuove. Sostituisce i due test originali elencati in tools/run_tests.py."""
from __future__ import annotations

import json
import shutil
import unittest
from unittest import mock

from dcek.contracts import Cost, Observation
from dcek.harness import Cycle, Harness
from dcek.genome import Genome
from dcek.llm import Cards
from dcek.store import Store

from tests.support import Script, TempCase, default_genome, judged, read, says, verified, wants
from tests.test_cli import EXAMPLES, one_step, run

CARDS = Cards.load(EXAMPLES / "schede")
ROLE = {name: CARDS.read(name).splitlines()[1] for name in CARDS.names}
VERIFIED = judged({"event": "VERIFIED", "confidence": 0.9, "rationale": ""})


def every_card(label: str = "pronto", names=tuple(CARDS.names)) -> list:
    """Le risposte di un passo che riguarda ogni scheda; con meno schede il validatore non viene chiamato."""
    replies = [wants(*(read(i, n) for i, n in enumerate(names, 1))),
               says("\n".join(f'{n}: {label} — "{ROLE[n]}"' for n in names)), VERIFIED]
    if len(names) == len(CARDS.names):
        replies.append(judged({"verdict": "PASSED", "evidence": list(ROLE.values()), "gaps": []}))
    return replies


class WithAModel(TempCase):
    def setUp(self) -> None:
        super().setUp()
        data = json.loads((EXAMPLES / "modello_claude.json").read_text(encoding="utf-8"))
        data["price_eur_per_mtok"] = {"input": 4, "output": 20}
        self.model = self.dir / "modello.json"
        self.model.write_text(json.dumps(data), encoding="utf-8")
        self.genome = str(EXAMPLES / "genoma_modello.json")
        self.folder = self.dir / "schede"  # una copia, da poter cambiare
        shutil.copytree(EXAMPLES / "schede", self.folder)

    def run_with(self, client, *extra: str):
        with mock.patch("dcek.cli.make_client", return_value=client):
            return run("run", "--db", str(self.db), "--model", str(self.model), "--cards", str(self.folder), "--json", *extra)

    def test_a_cycle_runs_to_done_and_passes_the_audit(self):
        client = Script(*every_card(), *one_step())
        code, out, err = self.run_with(client, "--genome", self.genome)
        self.assertEqual(code, 0, err)
        info = json.loads(out)
        self.assertEqual((info["stato"], info["azioni"], client.checked, client.replies), ("DONE", 2, 1, []))
        self.assertEqual((info["token"], info["euro"]), ("1200/300000", "0.011200/3.000000"))
        self.assertIn("Schede obbligatorie, tutte da leggere in questa azione: nodo_alfa, nodo_beta, nodo_gamma",
                      client.sessions[0].turns[0][1])
        notes = client.sessions[3].turns[0][1]
        self.assertIn("Appunti dei passi precedenti", notes)
        self.assertIn("nodo_gamma: pronto", notes)
        code, out, _ = run("audit", "--db", str(self.db))
        self.assertEqual((code, json.loads(out)["result"]), (0, "PASS"))

    def test_a_run_can_be_limited_and_taken_up_again(self):
        _, out, _ = self.run_with(Script(*every_card()), "--genome", self.genome, "--max-actions", "1")
        self.assertEqual((json.loads(out)["stato"], json.loads(out)["azioni"]), ("ACTIVE", 1))
        code, out, _ = self.run_with(Script(*one_step()))
        self.assertEqual((code, json.loads(out)["stato"], json.loads(out)["azioni"]), (0, "DONE", 2))

    def test_no_incomplete_reading_is_enough(self):
        self.run_with(Script(*every_card(names=("nodo_alfa", "nodo_beta"))), "--genome", self.genome, "--max-actions", "1")
        _, out, _ = run("log", "--db", str(self.db), "--json")
        last = json.loads(out)[-1]
        self.assertEqual((last["event"], last["payload"]["validation"]["gaps"]),
                         ("UNVERIFIED", ["nodo_gamma: scheda non letta in questa azione"]))

    def test_the_counter_check_covers_every_card_too(self):
        steps = [*every_card(names=("nodo_alfa",)), *every_card(names=("nodo_alfa",)), *every_card(), *one_step(),
                 *every_card("confermato", names=("nodo_beta",)), *every_card("confermato"), *one_step()]
        client = Script(*steps)
        code, out, err = self.run_with(client, "--genome", self.genome)
        self.assertEqual((code, json.loads(out)["stato"], client.replies), (0, "DONE", []), err)
        _, out, _ = run("log", "--db", str(self.db), "--json")
        outcomes = [(r["payload"]["goal"], r["event"]) for r in json.loads(out) if r["kind"] == "OUTCOME"]
        self.assertEqual(outcomes, [
            ("classifica", "UNVERIFIED"), ("classifica", "UNVERIFIED"), ("classifica", "VERIFIED"),
            ("confronta", "VERIFIED"), ("controverifica", "UNVERIFIED"), ("controverifica", "VERIFIED"),
            ("sintetizza", "VERIFIED")])

    def test_cards_changed_between_two_runs_stop_the_resume(self):
        self.run_with(Script(*every_card()), "--genome", self.genome, "--max-actions", "1")
        rows = len(json.loads(run("log", "--db", str(self.db), "--json")[1]))
        path = self.folder / "nodo_beta.txt"
        original = path.read_bytes()
        path.write_bytes(original + b"Nota aggiunta dopo.\n")
        client = Script(*one_step())
        code, _, err = self.run_with(client)
        self.assertEqual((code, client.calls), (2, 0))
        self.assertIn("diversi da quelli fissati all'apertura", err)
        self.assertEqual(len(json.loads(run("log", "--db", str(self.db), "--json")[1])), rows)
        path.write_bytes(original)
        self.assertEqual(json.loads(self.run_with(Script(*one_step()))[1])["stato"], "DONE")

    def test_a_cycle_opened_by_the_previous_version_is_not_continued_silently(self):
        with Store(self.db) as store:  # come la 0.2: apertura senza fonti fissate
            Harness(store, None, None, None, genome=Genome.load(self.genome), tools=CARDS.tools())
        code, _, err = self.run_with(Script(*one_step()))
        self.assertEqual(code, 2)
        self.assertIn("aperto senza fissare fonti", err)


class TheLog(TempCase):
    def test_an_outcome_that_was_not_applied_is_marked(self):
        case = self

        class Paused:
            def act(self, goal, ctx):
                Cycle(case.store()).operator("PAUSE")
                return Observation("fatto", Cost(), {"step": 0})

        h, _ = self.harness([verified("classifica")], actor=Paused(), genome=default_genome())
        h.tick()
        _, out, _ = run("log", "--db", str(self.db))
        rows = out.strip().splitlines()
        self.assertIn("registrato, non applicato", rows[-1])
        self.assertEqual(out.count("non applicato"), 1)


if __name__ == "__main__":
    unittest.main()
