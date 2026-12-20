"""Rilievi 5 e 6 nell'adattatore: appunti, citazioni senza contenuto, copertura di ogni scheda."""
from __future__ import annotations

import json
import unittest
from dataclasses import FrozenInstanceError

from dcek.contracts import ActionContext, Cost, Observation, ToolGate, fingerprint
from dcek.harness import Cycle, Harness
from dcek.llm import (
    VALIDATOR_SYSTEM, Brief, Cards, Coverage, ModelActor, ModelAdapters, ModelClassifier, ModelConfig,
    ModelConfigError, ModelValidator, Stop, ToolSpec, card_rows, coverage_for, locate, notes_from,
)
from dcek.store import Kind

from tests.support import Script, TempCase, default_genome, fake_clock, judged, read, says, wants

SHARED = "Canale: scambio di file una volta al giorno."
ALFA = "Ruolo: archivio dei verbali di riunione.\n" + SHARED
BETA = "Ruolo: traduzione di documenti tra lingue.\n" + SHARED
ROLE = {"alfa": ALFA.splitlines()[0], "beta": BETA.splitlines()[0]}
CARDS = Cards({"beta": BETA, "alfa": ALFA})
SPEC = CARDS.spec()
CLASSES = ["pronto", "da completare"]
SETTINGS = {
    "model": "modello-di-prova", "max_output_tokens": 1000, "min_output_tokens": 100, "max_tool_calls": 2,
    "price_eur_per_mtok": {"input": 2, "output": 10},
    "goals": {"classifica": {"instructions": "assegna una classe", "criterion": "ogni scheda ha una classe",
                             "card_classes": CLASSES},
              "sintetizza": {"instructions": "scrivi la proposta"}},
}
CONFIG = ModelConfig.from_dict(SETTINGS)
ROWS = {"alfa": f'alfa: pronto — "{ROLE["alfa"]}"', "beta": f'beta: da completare — "{ROLE["beta"]}"'}
COMPLETE = "\n".join(ROWS.values())
VERIFIED = judged({"event": "VERIFIED", "confidence": 0.9, "rationale": ""})


def source(name: str, text: str | None = None, tool: str = "leggi_scheda") -> dict:
    return {"tool": tool, "args": {"nome": name}, "text": {"alfa": ALFA, "beta": BETA}[name] if text is None else text}


BOTH = [source("alfa"), source("beta")]


def passed(*quotes: str, verdict: str = "PASSED", gaps=()):
    return judged({"verdict": verdict, "evidence": list(quotes), "gaps": list(gaps)})


class Rows(unittest.TestCase):
    """La forma «nome: classe — passaggio», con la decorazione che un modello può aggiungere."""

    def test_the_plain_form(self):
        self.assertEqual(card_rows('alfa: Da Completare — "un passaggio"'), [("alfa", "da completare", '"un passaggio"')])

    def test_decoration_is_ignored(self):
        for line in ("- alfa: pronto — x", "* **alfa**: pronto — x", "**alfa: pronto** — x", "1. `alfa`: *pronto* — x",
                     "  2) alfa : pronto – x", "> - alfa: pronto—x", "## alfa: pronto - x", "• alfa: pronto -- x"):
            with self.subTest(line=line):
                self.assertEqual(card_rows(line), [("alfa", "pronto", "x")])

    def test_only_the_first_dash_separates(self):
        self.assertEqual(card_rows("alfa: non-idoneo — x — y"), [("alfa", "non-idoneo", "x — y")])

    def test_what_is_not_there_is_empty(self):
        self.assertEqual(card_rows("alfa: pronto\nalfa\n"), [("alfa", "pronto", ""), ("alfa", "", "")])
        self.assertEqual(card_rows(""), [])


class WhatIsMissing(unittest.TestCase):
    def setUp(self) -> None:
        self.coverage = Coverage("classifica", SPEC, tuple(CLASSES))

    def missing(self, answer: str = COMPLETE, sources=BOTH, min_chars: int = 20) -> list[str]:
        return self.coverage.missing(answer, sources, min_chars)

    def test_nothing(self):
        self.assertEqual(self.missing(), [])
        self.assertEqual(self.missing("Premessa: ecco le classi.\n" + COMPLETE + "\nNota: fine."), [])

    def test_cards_that_were_not_read(self):
        self.assertEqual(self.missing(sources=[source("alfa")]), ["beta: scheda non letta in questa azione"])
        self.assertEqual(self.missing(sources=[]), ["alfa: scheda non letta in questa azione",
                                                    "beta: scheda non letta in questa azione"])
        self.assertEqual(len(self.missing(sources=[source("alfa"), source("beta", tool="altro")])), 1)

    def test_a_card_whose_content_is_not_the_expected_one(self):
        changed = source("beta", BETA + " ")
        for sources in ([source("alfa"), changed], [*BOTH, changed]):
            self.assertEqual(self.missing(sources=sources), ["beta: contenuto diverso da quello atteso"])

    def test_a_card_read_twice_is_fine(self):
        self.assertEqual(self.missing(sources=[*BOTH, source("beta")]), [])

    def test_a_card_without_its_row_or_with_two(self):
        self.assertEqual(self.missing(ROWS["alfa"]), ["beta: serve una riga con la classe, trovate 0"])
        self.assertEqual(self.missing(COMPLETE + "\n" + ROWS["beta"]), ["beta: serve una riga con la classe, trovate 2"])

    def test_a_class_that_is_not_allowed(self):
        self.assertEqual(self.missing(COMPLETE.replace("pronto", "forse")), ["alfa: classe non ammessa «forse»"])

    def test_the_case_of_a_class_does_not_matter(self):
        self.assertEqual(self.missing(COMPLETE.replace("pronto", "Pronto")), [])
        upper = Coverage("classifica", SPEC, ("PRONTO", "Da completare"))
        self.assertEqual(upper.missing(COMPLETE, BOTH, 20), [])

    def test_a_card_that_does_not_exist(self):
        gamma = f'gamma: pronto — "{ROLE["alfa"]}"'
        self.assertEqual(self.missing(COMPLETE + "\n" + gamma), ["gamma: scheda non prevista"])
        self.assertEqual(self.missing(COMPLETE + "\ngamma: non l'ho trovata"), [])  # non le assegna una classe

    def test_the_passage_must_come_from_that_very_card(self):
        wrong = ["beta: il passaggio nella sua riga non viene da questa scheda, o è troppo breve"]
        for passage in (ROLE["alfa"], "Ruolo: inventato di sana pianta.", "Ruolo", "", "-" * 30):
            with self.subTest(passage=passage):
                self.assertEqual(self.missing(f'{ROWS["alfa"]}\nbeta: da completare — "{passage}"'), wrong)
        self.assertEqual(self.missing(f'{ROWS["alfa"]}\nbeta: da completare — {SHARED}'), [])  # sta in entrambe

    def test_how_the_passage_may_be_written(self):
        role = ROLE["beta"]
        for passage in (role, f"«{role}»", f'"{role}".', f"“{role}” (dalla scheda beta)", f'"{role}" e "{SHARED}"'):
            with self.subTest(passage=passage):
                self.assertEqual(self.missing(f'{ROWS["alfa"]}\nbeta: pronto — {passage}'), [])

    def test_every_quoted_part_must_hold(self):
        for other in (ROLE["alfa"], "breve"):
            answer = f'{ROWS["alfa"]}\nbeta: pronto — "{ROLE["beta"]}" e "{other}"'
            self.assertEqual(len(self.missing(answer)), 1)

    def test_the_shortest_passage_allowed(self):
        size = len(ROLE["beta"])
        self.assertEqual(self.missing(min_chars=len(ROLE["alfa"])), [])
        self.assertEqual(self.missing(min_chars=size + 1), [
            f"{n}: il passaggio nella sua riga non viene da questa scheda, o è troppo breve" for n in ("alfa", "beta")])


class Validating(unittest.TestCase):
    def validate(self, *replies, answer: str = COMPLETE, sources=BOTH, goal: str = "classifica"):
        client = Script(*replies)
        observation = Observation(answer, meta={"sources": sources, "stop": Stop.END, "detail": "", "incomplete": ""})
        return ModelValidator(client, CONFIG, tools=[SPEC]).validate(goal, observation), client

    def test_a_complete_answer_confirmed_card_by_card(self):
        result, client = self.validate(passed(*ROLE.values()))
        self.assertEqual((result.verdict, result.gaps, len(result.evidence), client.calls), ("PASSED", (), 2, 1))

    def test_an_incomplete_answer_is_not_put_to_the_model(self):
        result, client = self.validate(answer=ROWS["alfa"], sources=[source("alfa")])
        self.assertEqual((result.verdict, result.evidence, result.cost, client.calls), ("NOT_PROVEN", (), Cost(), 0))
        self.assertEqual(result.gaps, ("beta: scheda non letta in questa azione",))

    def test_without_any_reading_every_card_is_named(self):
        result, _ = self.validate(sources=[])
        self.assertEqual(len(result.gaps), 2)

    def test_the_validator_too_must_quote_every_card(self):
        result, _ = self.validate(passed(ROLE["alfa"]))
        self.assertEqual((result.verdict, result.gaps), ("NOT_PROVEN", ("beta: nessun passaggio riportato dal verificatore",)))
        self.assertEqual(len(result.evidence), 1)

    def test_a_passage_shared_by_two_cards_speaks_for_both(self):
        self.assertEqual(self.validate(passed(SHARED))[0].verdict, "PASSED")

    def test_a_passage_too_short_speaks_for_none(self):
        result, _ = self.validate(passed(ROLE["alfa"], ROLE["beta"][:19]))
        self.assertEqual((result.verdict, len(result.gaps)), ("NOT_PROVEN", 2))

    def test_the_other_verdicts_need_no_coverage(self):
        for verdict in ("REFUTED", "NOT_PROVEN"):
            result, _ = self.validate(passed(ROLE["alfa"], verdict=verdict))
            self.assertEqual((result.verdict, result.gaps), (verdict, ()))

    def test_goals_that_do_not_ask_for_it_are_left_alone(self):
        result, _ = self.validate(passed(ROLE["alfa"]), answer="Alfa per primo.", sources=[source("alfa")], goal="sintetizza")
        self.assertEqual((result.verdict, result.gaps), ("PASSED", ()))

    def test_dashes_are_not_a_quote(self):
        line = "-" * 30
        self.assertIsNone(locate(line, [{"text": f"a\n{line}\nb"}], 20))
        result, _ = self.validate(passed(line), sources=[source("alfa", f"a\n{line}\nb")], goal="sintetizza")
        self.assertEqual((result.verdict, result.evidence, len(result.gaps)), ("NOT_PROVEN", (), 1))

    def test_the_model_is_told_that_a_pass_admits_no_gaps(self):
        self.assertIn("un PASSED con mancanze viene scartato", VALIDATOR_SYSTEM)
        self.assertIn("almeno un passaggio di ciascuna", VALIDATOR_SYSTEM)


class WhatEachRoleIsTold(unittest.TestCase):
    EXPECTED = ("Schede obbligatorie, tutte da leggere in questa azione: alfa, beta",
                "Classi ammesse: pronto, da completare", "una sola riga per scheda")

    def prompts(self, goal: str) -> list[str]:
        ctx = ActionContext(mission="m", stack=(goal,), caution=0, attempt=1, remaining_tokens=10_000,
                            remaining_eur_micro=10**6, gate=ToolGate((), {}))
        observation = Observation(COMPLETE, meta={"sources": BOTH})
        judge = [Script(VERIFIED), Script(passed(*ROLE.values()))]
        ModelClassifier(judge[0], CONFIG, tools=[SPEC]).classify(goal, observation)
        ModelValidator(judge[1], CONFIG, tools=[SPEC]).validate(goal, observation)
        return [ModelActor(Script(), CONFIG, tools=[SPEC]).prompt(goal, ctx),
                *(client.sessions[0].turns[0][1] for client in judge)]

    def test_all_three_see_the_whole_list(self):
        for prompt in self.prompts("classifica"):
            for words in self.EXPECTED:
                self.assertIn(words, prompt)

    def test_only_for_the_goals_that_need_it(self):
        for prompt in self.prompts("sintetizza"):
            self.assertNotIn("Schede obbligatorie", prompt)


class Configuring(unittest.TestCase):
    def config(self, **changes) -> ModelConfig:
        return ModelConfig.from_dict({**SETTINGS, **changes})

    def test_classes_are_read_and_optional(self):
        self.assertEqual(CONFIG.briefs["classifica"], Brief("assegna una classe", "ogni scheda ha una classe", tuple(CLASSES)))
        self.assertEqual(CONFIG.briefs["sintetizza"], Brief("scrivi la proposta", "", ()))

    def test_classes_that_make_no_sense(self):
        for classes in ([], None, "pronto", ["pronto", 1], ["pronto", "Pronto"], {"pronto": 1}):
            with self.subTest(classes=classes), self.assertRaisesRegex(ModelConfigError, "goals.x.card_classes"):
                self.config(goals={"x": {"card_classes": classes}})
        for raw in ([], {"altro": "x"}, {"criterion": 7}):
            with self.subTest(raw=raw), self.assertRaisesRegex(ModelConfigError, "goals.x:"):
                self.config(goals={"x": raw})

    def test_there_must_be_one_closed_list_of_cards(self):
        open_ended = ToolSpec("altro", "d", {})
        for tools in ((), (open_ended,), (SPEC, SPEC)):
            with self.subTest(tools=len(tools)), self.assertRaisesRegex(ModelConfigError, "classifica"):
                coverage_for(CONFIG, tools)
        self.assertEqual(set(coverage_for(CONFIG, (open_ended, SPEC))), {"classifica"})
        self.assertEqual(coverage_for(self.config(goals={}), ()), {})

    def test_every_role_refuses_an_impossible_requirement(self):
        for role in (ModelActor, ModelClassifier, ModelValidator):
            with self.subTest(role=role.__name__), self.assertRaises(ModelConfigError):
                role(Script(), CONFIG)

    def test_a_requirement_cannot_be_changed_afterwards(self):
        with self.assertRaises(FrozenInstanceError):
            coverage_for(CONFIG, [SPEC])["classifica"].classes = ("qualunque",)

    def test_all_cards_must_fit_in_one_action(self):
        with self.assertRaisesRegex(ModelConfigError, "max_tool_calls è 1.*2 schede"):
            coverage_for(self.config(max_tool_calls=1), [SPEC])
        coverage_for(self.config(max_tool_calls=2), [SPEC])

    def test_names_and_classes_must_fit_in_a_row(self):
        for name in ("a: b", "- a", "a\nb", " a", "*a*", "1. a"):
            with self.subTest(name=name), self.assertRaisesRegex(ModelConfigError, "non si può scrivere"):
                Coverage("classifica", Cards({"alfa": ALFA, name: BETA}).spec(), ("pronto",))
        for label in ("pronto — forse", "a - b", "", " pronto"):
            with self.subTest(label=label), self.assertRaisesRegex(ModelConfigError, "non si può scrivere"):
                Coverage("classifica", SPEC, ("pronto", label))
        Coverage("classifica", Cards({"nodo_alfa": ALFA, "Nodo è 2": BETA}).spec(), ("Non idoneo", "non-ora"))

    def test_the_cards_declare_their_own_fingerprints(self):
        self.assertEqual((SPEC.documents, SPEC.argument), ({"alfa": fingerprint(ALFA), "beta": fingerprint(BETA)}, "nome"))
        self.assertEqual(list(SPEC.documents), ["alfa", "beta"])
        self.assertEqual((ToolSpec("n", "d", {}).documents, ToolSpec("n", "d", {}).argument), ({}, ""))


class InsideTheHarness(TempCase):
    def cycle(self, client, **options) -> Harness:
        store = self.store()
        roles = ModelAdapters(client, CONFIG, tools=[SPEC], read_only=True, notes=lambda: notes_from(store.records()))
        self.roles = roles
        return Harness(store, roles.actor, roles.classifier, roles.validator, genome=default_genome(),
                       tools=CARDS.tools(), clock=fake_clock(), inputs=roles.inputs, **options)

    def test_what_is_fixed_at_the_opening(self):
        h = self.cycle(Script())
        self.assertEqual(h.store.records()[0].payload["inputs"], {
            "documents": {"leggi_scheda": {"alfa": fingerprint(ALFA), "beta": fingerprint(BETA)}},
            "card_classes": {"classifica": CLASSES}})
        only_tool = ModelAdapters(Script(), ModelConfig.from_dict({**SETTINGS, "goals": {}}), tools=[ToolSpec("n", "d", {})])
        self.assertEqual(only_tool.inputs, {"documents": {}, "card_classes": {}})

    def test_the_fingerprint_expected_is_the_one_the_log_records(self):
        h = self.cycle(Script(wants(read(1, "alfa"), read(2, "beta")), says(COMPLETE), VERIFIED, passed(*ROLE.values())))
        self.assertEqual(h.tick().done, frozenset({0}))
        read_now = {entry["args"]["nome"]: entry["sha256"] for entry in h.store.last().payload["tool_log"]}
        self.assertEqual(read_now, self.roles.inputs["documents"]["leggi_scheda"])

    def test_a_missing_card_is_recorded_and_told_to_the_next_attempt(self):
        client = Script(wants(read(1, "alfa")), says(ROWS["alfa"]), VERIFIED,
                        wants(read(1, "alfa"), read(2, "beta")), says(COMPLETE), VERIFIED, passed(*ROLE.values()))
        h = self.cycle(client)
        state = h.tick()
        last = h.store.last()
        self.assertEqual((last.event, state.done, state.caution), ("UNVERIFIED", frozenset(), 1))
        self.assertEqual(last.payload["validation"]["gaps"], ["beta: scheda non letta in questa azione"])
        self.assertEqual(h.tick().done, frozenset({0}))
        self.assertIn("beta: scheda non letta in questa azione", client.sessions[2].turns[0][1])
        self.assertEqual((client.replies, h.audit()), ([], []))

    def test_a_pass_with_gaps_is_not_a_success(self):
        h = self.cycle(Script(wants(read(1, "alfa"), read(2, "beta")), says(COMPLETE), VERIFIED,
                              passed(*ROLE.values(), gaps=["manca la data"])))
        h.tick()
        self.assertEqual(h.store.last().event, "UNVERIFIED")

    def test_an_outcome_discarded_by_a_pause_is_not_a_note(self):
        def pause():
            Cycle(self.store()).operator("PAUSE")
            return says(COMPLETE)

        first = [wants(read(1, "alfa"), read(2, "beta")), pause, VERIFIED, passed(*ROLE.values())]
        client = Script(*first, wants(read(1, "alfa"), read(2, "beta")), says(COMPLETE), VERIFIED, passed(*ROLE.values()))
        h = self.cycle(client)
        self.assertEqual((h.tick().status, h.store.last().event), ("PAUSED", "VERIFIED"))
        self.assertEqual(notes_from(h.store.records()), [])
        h.operator("RESUME")
        self.assertEqual(h.tick().done, frozenset({0}))  # leggere non ha effetti: si rilegge
        self.assertNotIn("Appunti", client.sessions[3].turns[0][1])
        self.assertEqual([n["esito"] for n in notes_from(h.store.records())], ["VERIFIED"])
        self.assertEqual(sum(r.kind == Kind.OUTCOME for r in h.store.records()), 2)  # nel registro restano entrambi


class TheShippedExample(unittest.TestCase):
    def test_only_the_goals_about_every_card_require_them(self):
        from tests.test_cli import EXAMPLES
        goals = json.loads((EXAMPLES / "modello_claude.json").read_text(encoding="utf-8"))["goals"]
        self.assertEqual({name: raw["card_classes"] for name, raw in goals.items() if "card_classes" in raw},
                         {"classifica": ["pronto", "da completare", "non idoneo"],
                          "controverifica": ["confermato", "elemento contrario"]})


if __name__ == "__main__":
    unittest.main()
