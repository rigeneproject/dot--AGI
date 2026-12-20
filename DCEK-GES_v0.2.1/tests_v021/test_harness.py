"""Rilievi 4 e 5: azioni interrotte, esiti arrivati a ciclo sospeso, fonti fissate all'apertura."""
from __future__ import annotations

from dcek.adapters import SimulatedCrash
from dcek.contracts import Cost, Observation
from dcek.harness import Cycle, Harness, HarnessError, applied, audit
from dcek.store import Kind

from tests.support import TempCase, verified
from tests.test_harness import opening, write

TWO_STEPS = [verified("classifica"), verified("sintetizza")]
PAUSES = {"nessun comando": (), "una pausa": ("PAUSE", "RESUME"), "due pause": ("PAUSE", "RESUME") * 2}


def intents(store) -> list[int]:
    return [r.payload["attempt"] for r in store.records() if r.kind == Kind.INTENT]


def kinds(store) -> list[str]:
    return [r.event or r.kind for r in store.records()]


class Effects:
    """Esecutore che conta i propri effetti esterni e può ricevere comandi mentre lavora."""

    def __init__(self, case, *commands: str, error: Exception | None = None, repeatable: bool = False) -> None:
        self.case, self.commands, self.error, self.repeatable, self.count = case, commands, error, repeatable, 0

    def idempotent(self, goal):
        return self.repeatable

    def act(self, goal, ctx):
        self.count += 1
        if self.count == 1:
            for command in self.commands:
                Cycle(self.case.store()).operator(command)
            if self.error:
                raise self.error
        return Observation(f"risposta {self.count}", Cost(tokens=50), {"step": 0})


class AfterAnInterruption(TempCase):
    def interrupted(self, name: str, commands, *, idempotent: bool):
        store = self.store(self.dir / f"{name} {idempotent}.sqlite")
        h, _ = self.harness([verified("classifica", crash=True)], store=store, idempotent=idempotent)
        with self.assertRaises(SimulatedCrash):
            h.tick()
        for command in commands:
            h.operator(command)
        again, _ = self.harness(TWO_STEPS, store=store, idempotent=idempotent)
        return again

    def test_commands_in_between_do_not_make_it_repeatable(self):
        for name, commands in PAUSES.items():
            with self.subTest(name=name):
                h = self.interrupted(name, commands, idempotent=False)
                state = h.tick()
                self.assertEqual((state.status, state.reason), ("REVIEW", "UNCLEAR"))
                self.assertEqual(intents(h.store), [1])  # nessuna seconda esecuzione
                last = h.store.last()
                self.assertEqual((last.kind, last.payload["attempt"], last.payload["goal"]), ("CONTROL", 1, "classifica"))
                self.assertIn("interrotta senza esito", last.payload["note"])
                self.assertEqual(h.audit(), [])

    def test_a_repeatable_one_resumes_the_same_intent(self):
        for name, commands in PAUSES.items():
            with self.subTest(name=name):
                h = self.interrupted(name, commands, idempotent=True)
                self.assertEqual(h.run().status, "DONE")
                self.assertEqual(intents(h.store), [1, 2])  # due azioni, nessun intento rimasto aperto
                outcomes = [r for r in h.store.records() if r.kind == Kind.OUTCOME]
                self.assertEqual([r.payload["attempt"] for r in outcomes], [1, 2])
                self.assertNotIn("late", outcomes[0].payload)  # i comandi erano prima della ripresa, non durante
                self.assertEqual(h.audit(), [])

    def test_it_is_the_last_action_that_counts(self):
        h, _ = self.harness([verified("classifica"), verified("sintetizza", crash=True)])
        h.tick()
        with self.assertRaises(SimulatedCrash):
            h.tick()
        h.operator("PAUSE")
        h.operator("RESUME")
        self.assertEqual(h.tick().status, "REVIEW")
        self.assertEqual((h.store.last().payload["attempt"], h.store.last().payload["goal"]), (2, "sintetizza"))


class OutcomesDuringAPause(TempCase):
    def paused(self, actor, steps=TWO_STEPS):
        h, _ = self.harness(steps, actor=actor)
        return h, h.tick()

    def test_they_are_recorded_but_not_applied(self):
        h, state = self.paused(Effects(self, "PAUSE"))
        self.assertEqual((state.status, state.ticks, state.done), ("PAUSED", 0, frozenset()))
        self.assertEqual(kinds(h.store), ["START", "INTENT", "PAUSE", "VERIFIED"])
        self.assertFalse(applied(h.store.records(), 3))
        self.assertTrue(h.store.last().payload["late"])
        self.assertEqual(h.spent(), Cost(tokens=50))  # la spesa si conta comunque

    def test_an_action_with_effects_is_not_run_again_after_the_resume(self):
        for error in (None, RuntimeError("guasto dopo l'effetto")):
            with self.subTest(error=error):
                self.db = self.dir / f"{error}.sqlite"
                actor = Effects(self, "PAUSE", error=error)
                h, _ = self.paused(actor)
                h.operator("RESUME")
                state = h.tick()
                self.assertEqual((state.status, state.reason, actor.count), ("REVIEW", "UNCLEAR", 1))
                last = h.store.last()
                self.assertEqual((last.payload["attempt"], last.payload["goal"]), (1, "classifica"))
                self.assertIn("ciclo sospeso", last.payload["note"])
                self.assertEqual(h.audit(), [])

    def test_a_repeatable_action_is_run_again_as_a_new_one(self):
        actor = Effects(self, "PAUSE", repeatable=True)
        h, _ = self.paused(actor)
        h.operator("RESUME")
        state = h.tick()
        self.assertEqual((state.status, state.done, actor.count), ("ACTIVE", frozenset({0}), 2))
        self.assertEqual(intents(h.store), [1, 2])
        self.assertEqual(h.audit(), [])

    def test_the_outcome_that_ends_the_cycle_was_applied(self):
        h, _ = self.harness(TWO_STEPS)
        self.assertEqual(h.run().status, "DONE")
        records = h.store.records()
        self.assertEqual([applied(records, i) for i, r in enumerate(records) if r.kind == Kind.OUTCOME], [True, True])

    def test_an_outcome_after_a_stop_was_not_applied(self):
        h, state = self.paused(Effects(self, "STOP"))
        self.assertEqual((state.status, h.store.last().event), ("STOPPED", "VERIFIED"))
        self.assertFalse(applied(h.store.records(), len(h.store.records()) - 1))

    def test_a_pause_already_lifted_does_not_discard_the_outcome(self):
        actor = Effects(self, "PAUSE", "RESUME")
        h, state = self.paused(actor)
        self.assertEqual((state.status, state.done), ("ACTIVE", frozenset({0})))
        self.assertTrue(applied(h.store.records(), len(h.store.records()) - 1))
        self.assertEqual((h.tick().status, actor.count), ("DONE", 2))  # il ciclo prosegue con l'obiettivo dopo


class OneActionAtATime(TempCase):
    """Il controllo del registro riconosce la doppia azione che la 0.2 poteva lasciare."""

    def test_an_action_started_over_an_open_one_is_reported(self):
        store = self.store()
        write(store, Kind.START, payload=opening())
        for attempt in (1, 2):
            write(store, Kind.INTENT, payload={"attempt": attempt, "goal": "classifica"}, key=f"intent:{attempt}")
        problems = audit(store)
        self.assertEqual(len(problems), 1)
        self.assertIn("riga 3", problems[0])
        self.assertIn("riga 2", problems[0])
        with self.assertRaises(HarnessError):  # e un registro così non viene ripreso
            self.harness(TWO_STEPS, store=store)

    def test_each_overlap_is_reported_against_the_previous_action(self):
        store = self.store()
        write(store, Kind.START, payload=opening())
        for attempt in (1, 2, 3):
            write(store, Kind.INTENT, payload={"attempt": attempt}, key=f"intent:{attempt}")
        self.assertEqual([("riga 3:" in p, "riga 2 " in p) for p in audit(store)], [(True, True), (False, False)])
        self.assertIn("riga 3 ", audit(store)[1])

    def test_an_outcome_closes_its_action(self):
        store = self.store()
        write(store, Kind.START, payload=opening())
        for attempt in (1, 2):
            write(store, Kind.INTENT, payload={"attempt": attempt}, key=f"intent:{attempt}")
            write(store, Kind.OUTCOME, payload={"attempt": attempt}, key=f"outcome:{attempt}")
        self.assertEqual(audit(store), [])


class FixedInputs(TempCase):
    INPUTS = {"documents": {"leggi_scheda": {"A": "impronta"}}, "card_classes": {"classifica": ("pronto", "no")}}

    def open(self, inputs, **options):
        script = self.harness(TWO_STEPS, store=self.store(self.dir / "altro.sqlite"))[1]
        genome = None if self.db.exists() else self.harness([], store=self.store(self.dir / "altro.sqlite"))[0].genome
        return Harness(self.store(), script.actor, script.classifier, script.validator, genome=genome,
                       tools=script.tools(), inputs=inputs, **options)

    def test_they_are_written_at_the_opening_before_any_action(self):
        h = self.open(self.INPUTS)
        first = h.store.records()[0]
        self.assertEqual((len(h.store.records()), first.kind), (1, Kind.START))
        self.assertEqual(first.payload["inputs"], {"documents": {"leggi_scheda": {"A": "impronta"}},
                                                   "card_classes": {"classifica": ["pronto", "no"]}})

    def test_the_same_ones_reopen_the_cycle(self):
        self.open(self.INPUTS)
        self.assertEqual(self.open(self.INPUTS).run().status, "DONE")

    def test_other_ones_do_not(self):
        self.open(self.INPUTS)
        for other in ({}, None, {**self.INPUTS, "documents": {"leggi_scheda": {"A": "cambiata"}}}):
            with self.subTest(other=other), self.assertRaisesRegex(HarnessError, "diversi da quelli fissati"):
                self.open(other)

    def test_a_cycle_opened_without_them_says_so(self):
        h = self.open(None)
        self.assertNotIn("inputs", h.store.records()[0].payload)
        self.open(None)
        with self.assertRaisesRegex(HarnessError, "senza fissare fonti"):
            self.open(self.INPUTS)
