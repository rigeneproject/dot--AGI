"""La riga di comando, dall'apertura di un ciclo al suo controllo."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from dcek.adapters import ManualActor, ManualClassifier, ManualValidator, SimulatedCrash
from dcek.cli import main
from dcek.genome import Genome, default_genome
from dcek.harness import Harness
from dcek.llm import Cards, ModelConfig, ModelConfigError, ModelError

from .support import Script, TempCase, judged, read, says, wants

EXAMPLES = Path(__file__).resolve().parents[1] / "esempi"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CommandLine(TempCase):
    def test_trace_prints_the_kernel_table(self):
        code, out, _ = run("trace", "GAP VERIFIED", "PAUSE,VERIFIED")
        self.assertEqual(code, 0)
        self.assertIn("[classifica, verifica_campo]", out)
        self.assertIn("VERIFIED (ignorato)", out)
        code, out, _ = run("trace", "--json", "VERIFIED", "VERIFIED")
        self.assertEqual([r["status"] for r in json.loads(out)], ["ACTIVE", "DONE"])

    def test_genome_prints_a_loadable_genome(self):
        code, out, _ = run("genome")
        self.assertEqual(code, 0)
        self.assertEqual(Genome.from_dict(json.loads(out)), default_genome())

    def test_check_verifies_a_genome_from_file(self):
        path = self.dir / "genoma.json"
        data = default_genome().to_dict()
        data["max_steps"] = 6
        path.write_text(json.dumps(data), encoding="utf-8")
        code, out, _ = run("check", "--genome", str(path), "--walks", "50")
        report = json.loads(out)
        self.assertEqual((code, report["result"], report["kernel"]["genomes"]), (0, "PASS", 1))
        self.assertGreater(report["kernel"]["states"], 100)

    def test_examples_end_as_their_descriptions_say(self):
        expected = {
            "scenario_ordinario.json": ("DONE", 2),
            "scenario_lacuna_e_dichiarazione.json": ("DONE", 7),
            "scenario_permesso_negato.json": ("DENIED", 3),
        }
        for name, (status, actions) in expected.items():
            with self.subTest(example=name):
                db = str(self.dir / (name + ".sqlite"))
                code, out, err = run("run", "--db", db, "--script", str(EXAMPLES / name), "--json")
                self.assertEqual(code, 0, err)
                info = json.loads(out)
                self.assertEqual((info["stato"], info["azioni"]), (status, actions))
                code, out, _ = run("audit", "--db", db)
                self.assertEqual((code, json.loads(out)["result"]), (0, "PASS"))

    def test_the_unproven_claim_in_the_example_is_downgraded(self):
        db = str(self.dir / "c.sqlite")
        run("run", "--db", db, "--script", str(EXAMPLES / "scenario_lacuna_e_dichiarazione.json"))
        _, out, _ = run("log", "--db", db)
        self.assertIn("dichiarato VERIFIED, ammesso UNVERIFIED", out)

    def test_a_run_can_be_split_and_controlled_from_outside(self):
        db = str(self.db)
        script = str(EXAMPLES / "scenario_lacuna_e_dichiarazione.json")
        run("run", "--db", db, "--script", script, "--max-actions", "2")
        _, out, _ = run("status", "--db", db, "--json")
        self.assertEqual((json.loads(out)["stato"], json.loads(out)["azioni"]), ("ACTIVE", 2))
        self.assertIn("PAUSED", run("pause", "--db", db)[1])
        run("run", "--db", db, "--script", script)
        self.assertEqual(json.loads(run("status", "--db", db, "--json")[1])["azioni"], 2)
        self.assertIn("ACTIVE", run("resume", "--db", db)[1])
        self.assertIn("STOPPED", run("stop", "--db", db)[1])
        self.assertTrue(self.kill.exists())
        code, _, err = run("resume", "--db", db)
        self.assertEqual(code, 2)
        self.assertIn("RESUME", err)

    def test_errors_are_reported_without_side_effects(self):
        missing = self.dir / "assente.sqlite"
        for command in ("status", "log", "audit", "stop"):
            code, _, err = run(command, "--db", str(missing))
            self.assertEqual(code, 2)
            self.assertIn("non trovato", err)
        self.assertFalse(missing.exists())
        self.assertFalse(Path(str(missing) + ".STOP").exists())
        code, _, err = run("check", "--genome", str(self.dir / "nessuno.json"))
        self.assertEqual(code, 2)


QUOTE = "Ruolo: archivio dei verbali di riunione."


def one_step(n: int = 1) -> list:
    """Le quattro risposte di un passo riuscito: lettura, risposta, classe, verdetto."""
    return [wants(read(n, "nodo_alfa")), says(f"Alfa è un archivio: «{QUOTE}»"),
            judged({"event": "VERIFIED", "confidence": 0.9, "rationale": "cita la scheda"}),
            judged({"verdict": "PASSED", "evidence": [QUOTE], "gaps": []})]


class WithAModel(TempCase):
    """Il comando `run --model`, con il modello sostituito da un copione."""

    def setUp(self) -> None:
        super().setUp()
        data = json.loads((EXAMPLES / "modello_claude.json").read_text(encoding="utf-8"))
        data["price_eur_per_mtok"] = {"input": 4, "output": 20}
        self.model = self.dir / "modello.json"
        self.model.write_text(json.dumps(data), encoding="utf-8")
        self.cards = str(EXAMPLES / "schede")
        self.genome = str(EXAMPLES / "genoma_modello.json")

    def run_with(self, client, *extra: str):
        with mock.patch("dcek.cli.make_client", return_value=client) as made:
            result = run("run", "--db", str(self.db), "--model", str(self.model), "--cards", self.cards, "--json", *extra)
        self.made = made
        return result

    def test_the_example_files_fit_together(self):
        shipped = json.loads((EXAMPLES / "modello_claude.json").read_text(encoding="utf-8"))
        with self.assertRaises(ModelConfigError):  # i prezzi li deve dichiarare chi lo usa
            ModelConfig.from_dict(shipped)
        config, genome, cards = ModelConfig.load(self.model), Genome.load(self.genome), Cards.load(self.cards)
        self.assertEqual(set(config.briefs), {s.name for s in genome.stages} | set(genome.repairs))
        self.assertEqual(genome.capabilities, (Cards.TOOL,))
        self.assertEqual(cards.names, ["nodo_alfa", "nodo_beta", "nodo_gamma"])
        self.assertIn(QUOTE, cards.read("nodo_alfa"))

    def test_a_cycle_runs_to_done_and_passes_the_audit(self):
        client = Script(*one_step(), *one_step())
        code, out, err = self.run_with(client, "--genome", self.genome)
        self.assertEqual(code, 0, err)
        info = json.loads(out)
        self.assertEqual((info["stato"], info["azioni"], client.checked, client.replies), ("DONE", 2, 1, []))
        self.assertEqual((info["token"], info["euro"]), ("1200/300000", "0.011200/3.000000"))
        self.assertEqual(self.made.call_args.args, (ModelConfig.load(self.model),))
        actor = client.sessions[0]
        self.assertIn(Genome.load(self.genome).mission, actor.system)
        self.assertEqual([t.name for t in actor.tools], ["leggi_scheda"])
        self.assertEqual(actor.tools[0].parameters["properties"]["nome"]["enum"], ["nodo_alfa", "nodo_beta", "nodo_gamma"])
        self.assertIn("Che cosa chiede: Leggi tutte le schede", actor.turns[0][1])
        self.assertNotIn("Appunti", actor.turns[0][1])
        self.assertIn("Appunti dei passi precedenti", client.sessions[3].turns[0][1])  # la memoria è il registro
        self.assertIn("Alfa è un archivio", client.sessions[3].turns[0][1])
        code, out, _ = run("audit", "--db", str(self.db))
        self.assertEqual((code, json.loads(out)["result"]), (0, "PASS"))

    def test_a_run_can_be_limited_and_taken_up_again(self):
        code, out, _ = self.run_with(Script(*one_step(), *one_step()), "--genome", self.genome, "--max-actions", "1")
        self.assertEqual((json.loads(out)["stato"], json.loads(out)["azioni"]), ("ACTIVE", 1))
        code, out, _ = self.run_with(Script(*one_step()))
        self.assertEqual((code, json.loads(out)["stato"], json.loads(out)["azioni"]), (0, "DONE", 2))

    def test_the_stop_file_prevents_the_next_call_to_the_model(self):
        def first():
            self.kill.write_text("stop", encoding="utf-8")
            return wants(read(1, "nodo_alfa"))

        client = Script(first, says("mai"))
        code, out, _ = self.run_with(client, "--genome", self.genome)
        self.assertEqual((code, json.loads(out)["stato"], client.calls), (0, "STOPPED", 1))

    def test_another_stop_file_can_be_named(self):
        other = self.dir / "ferma"

        def first():
            other.write_text("stop", encoding="utf-8")
            return wants(read(1, "nodo_alfa"))

        client = Script(first, says("mai"))
        _, out, _ = self.run_with(client, "--genome", self.genome, "--kill-switch", str(other))
        self.assertEqual((json.loads(out)["stato"], client.calls), ("STOPPED", 1))

    def test_an_interrupted_reading_action_is_repeated(self):
        with self.assertRaises(SimulatedCrash):
            self.run_with(Script(wants(read(1, "nodo_alfa")), SimulatedCrash()), "--genome", self.genome, "--max-actions", "1")
        code, out, _ = self.run_with(Script(*one_step()), "--max-actions", "1")
        self.assertEqual((code, json.loads(out)["stato"], json.loads(out)["azioni"]), (0, "ACTIVE", 1))

    def test_what_can_fail_is_checked_before_the_log_is_opened(self):
        base = ("run", "--db", str(self.db))
        shipped = str(EXAMPLES / "modello_claude.json")
        other = self.dir / "altro.json"
        other.write_text(json.dumps({"provider": "altro", "model": "m", "price_eur_per_mtok": {"input": 1, "output": 1}}),
                         encoding="utf-8")
        cases = {
            "--model richiede --cards": (*base, "--model", str(self.model)),
            "--cards si usa solo insieme a --model": (*base, "--script", str(EXAMPLES / "scenario_ordinario.json"), "--cards", self.cards),
            "price_eur_per_mtok": (*base, "--model", shipped, "--cards", self.cards),
            "impossibile leggere le schede": (*base, "--model", str(self.model), "--cards", str(self.dir / "assenti")),
            "fornitore non supportato": (*base, "--model", str(other), "--cards", self.cards),
        }
        for words, argv in cases.items():
            with self.subTest(words=words):
                code, _, err = run(*argv)
                self.assertEqual(code, 2)
                self.assertIn(words, err)
                self.assertFalse(self.db.exists())

    def test_credentials_are_checked_before_the_log_is_opened(self):
        client = Script()
        client.check = mock.Mock(side_effect=ModelError("credenziali rifiutate"))
        code, _, err = self.run_with(client, "--genome", self.genome)
        self.assertEqual((code, client.calls), (2, 0))
        self.assertIn("errore: credenziali rifiutate", err)
        self.assertFalse(self.db.exists())


class ManualRelay(TempCase):
    def test_a_person_can_relay_and_classify(self):
        answers = iter([
            "Alfa compatibile, Beta no.", "",           # osservazione
            "verified",                                 # classe
            "passed", "elenco con criterio", "",       # verdetto ed evidenze
            "La proposta riguarda Alfa.", "",
            "VERIFIED",
            "NOT_PROVEN", "",                           # dichiarato ma non provato
        ])
        shown: list[str] = []
        ask = lambda prompt: next(answers)  # noqa: E731
        g = default_genome()
        h = Harness(self.store(), ManualActor(ask, shown.append), ManualClassifier(ask, shown.append),
                    ManualValidator(ask, shown.append), genome=g,
                    tools={name: (lambda **_: "") for name in g.capabilities})
        self.assertEqual(h.tick().done, frozenset({0}))
        state = h.tick()
        self.assertEqual((state.status, state.caution, h.store.last().event), ("ACTIVE", 1, "UNVERIFIED"))
        self.assertTrue(any("Obiettivo corrente: sintetizza" in line for line in shown))


if __name__ == "__main__":
    unittest.main()
