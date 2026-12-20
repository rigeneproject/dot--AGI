"""L'harness possiede stato, budget, permessi e arresto."""
from __future__ import annotations

import hashlib
import sqlite3
import unittest

from dcek.adapters import SimulatedCrash
from dcek.contracts import (
    BudgetExceeded, Classification, Cost, Observation, PermissionDenied, ToolGate, Validation, declared_cost,
)
from dcek.genome import default_genome
from dcek.harness import Cycle, Harness, HarnessError, audit
from dcek.kernel import INITIAL, state_to_dict, step
from dcek.store import ConcurrencyError, Kind, Store

from .support import TempCase, genome_with_budget, verified

TWO_STEPS = [verified("classifica"), verified("sintetizza")]


def kinds(store: Store) -> list[str]:
    return [r.kind for r in store.records()]


class OrdinaryRun(TempCase):
    def test_runs_to_done_and_the_log_explains_why(self):
        h, _ = self.harness(TWO_STEPS)
        state = h.run()
        self.assertEqual(state.status, "DONE")
        self.assertEqual(kinds(h.store), ["START", "INTENT", "OUTCOME", "INTENT", "OUTCOME"])
        self.assertEqual(h.audit(), [])
        self.assertEqual(h.spent(), Cost(tokens=200))
        last = h.store.last()
        self.assertEqual(last.payload["validation"]["evidence"], ["prova"])
        self.assertEqual(h.store.records()[0].payload["digest"], default_genome().digest())

    def test_a_granted_tool_is_called_through_the_gate(self):
        h, _ = self.harness([verified("classifica", tool="leggi_scheda", tool_args={"nome": "A"})])
        h.tick()
        payload = h.store.last().payload
        self.assertIn("scheda fittizia A", payload["observation"])
        self.assertEqual(payload["tools"], ["leggi_scheda"])

    def test_a_finished_cycle_does_nothing_more(self):
        h, _ = self.harness(TWO_STEPS)
        h.run()
        rows = len(h.store.records())
        self.assertEqual(h.tick().status, "DONE")
        self.assertEqual(len(h.store.records()), rows)


class WhatCountsAsSuccess(TempCase):
    def test_a_claim_without_proof_earns_no_credit(self):
        h, _ = self.harness([
            {"goal": "classifica", "event": "VERIFIED", "verdict": "NOT_PROVEN", "confidence": 0.99},
            {"goal": "classifica", "event": "VERIFIED", "verdict": "PASSED", "evidence": []},
        ])
        state = h.run(max_actions=2)
        self.assertEqual((state.status, state.done, state.caution), ("ACTIVE", frozenset(), 2))
        outcomes = [r for r in h.store.records() if r.kind == Kind.OUTCOME]
        self.assertEqual([r.event for r in outcomes], ["UNVERIFIED", "UNVERIFIED"])
        self.assertEqual(outcomes[0].payload["classification"]["event"], "VERIFIED")

    def test_a_refuted_claim_is_a_failure(self):
        h, _ = self.harness([{"event": "VERIFIED", "verdict": "REFUTED"}])
        state = h.tick()
        self.assertEqual((state.status, state.retries, h.store.last().event), ("ACTIVE", 1, "FAILED"))

    def test_low_confidence_goes_to_human_review(self):
        h, _ = self.harness([verified(confidence=0.3)])
        state = h.tick()
        self.assertEqual((state.status, state.reason), ("REVIEW", "UNCLEAR"))

    def test_the_environment_cannot_emit_control_events(self):
        h, _ = self.harness([{"event": "RESUME"}])
        state = h.tick()
        self.assertEqual((state.status, state.reason), ("INVALID", "UNKNOWN"))


class StopAndPause(TempCase):
    def test_kill_switch_stops_before_any_action(self):
        h, _ = self.harness(TWO_STEPS)
        self.kill.write_text("stop", encoding="utf-8")
        state = h.run()
        self.assertEqual((state.status, state.reason), ("STOPPED", "STOP"))
        self.assertEqual(kinds(h.store), ["START", "CONTROL"])

    def test_kill_switch_during_an_action_discards_its_outcome(self):
        test = self

        class TouchingActor:
            def act(self, goal, ctx):
                test.kill.write_text("stop", encoding="utf-8")
                return Observation("fatto", Cost(tokens=50), {"step": 0})

        h, _ = self.harness([verified("classifica")], actor=TouchingActor())
        state = h.tick()
        self.assertEqual((state.status, state.done), ("STOPPED", frozenset()))
        payload = h.store.last().payload
        self.assertEqual(payload["superseded"]["event"], "VERIFIED")
        self.assertEqual(h.spent(), Cost(tokens=50))  # la spesa resta contabilizzata

    def test_operator_stop_during_an_action_wins(self):
        test = self

        class InterruptedActor:
            def act(self, goal, ctx):
                Cycle(test.store()).operator("STOP")
                return Observation("fatto", Cost(), {"step": 0})

        h, _ = self.harness([verified("classifica")], actor=InterruptedActor())
        state = h.tick()
        self.assertEqual((state.status, state.done), ("STOPPED", frozenset()))
        self.assertTrue(h.store.last().payload["late"])
        self.assertEqual(h.audit(), [])

    def test_pause_holds_until_an_explicit_resume(self):
        h, _ = self.harness(TWO_STEPS)
        h.tick()
        self.assertEqual(h.operator("PAUSE").status, "PAUSED")
        rows = len(h.store.records())
        self.assertEqual(h.run().status, "PAUSED")
        self.assertEqual(len(h.store.records()), rows)  # in pausa nessuna azione parte
        self.assertEqual(h.operator("RESUME").status, "ACTIVE")
        self.assertEqual(h.run().status, "DONE")
        self.assertEqual(h.audit(), [])

    def test_resume_is_refused_unless_paused(self):
        h, _ = self.harness(TWO_STEPS)
        with self.assertRaises(HarnessError):
            h.operator("RESUME")
        with self.assertRaises(HarnessError):
            h.operator("VERIFIED")
        h.operator("STOP")
        with self.assertRaises(HarnessError):
            h.operator("RESUME")
        self.assertEqual(h.state.status, "STOPPED")


class Budget(TempCase):
    def test_token_budget_stops_the_cycle_before_the_next_action(self):
        g = genome_with_budget(tokens=250, eur_micro=10**9, reserve_tokens=100, reserve_eur_micro=0)
        h, _ = self.harness([verified("classifica", tokens=200), verified("sintetizza")], genome=g)
        state = h.run()
        self.assertEqual((state.status, state.reason), ("BUDGET", "EXHAUSTED"))
        self.assertEqual(kinds(h.store).count("INTENT"), 1)
        self.assertIn("token", h.store.last().payload["note"])

    def test_euro_budget_stops_the_cycle_before_the_next_action(self):
        g = genome_with_budget(tokens=10**6, eur_micro=10_000, reserve_tokens=0, reserve_eur_micro=1_000)
        h, _ = self.harness([verified("classifica", eur="0.0095"), verified("sintetizza")], genome=g)
        state = h.run()
        self.assertEqual((state.status, state.reason), ("BUDGET", "EXHAUSTED"))
        self.assertEqual(kinds(h.store).count("INTENT"), 1)
        self.assertIn("euro", h.store.last().payload["note"])

    def test_an_overdraft_is_bounded_by_one_action(self):
        g = genome_with_budget(tokens=100, eur_micro=0, reserve_tokens=0, reserve_eur_micro=0)
        h, _ = self.harness([verified("classifica", tokens=5000), verified("sintetizza")], genome=g)
        self.assertEqual(h.run().status, "BUDGET")
        self.assertEqual(h.spent().tokens, 5000)
        self.assertEqual(kinds(h.store).count("INTENT"), 1)

    def test_zero_cost_run_fits_a_zero_budget(self):
        g = genome_with_budget()
        h, _ = self.harness([verified("classifica", tokens=0), verified("sintetizza", tokens=0)], genome=g)
        self.assertEqual(h.run().status, "DONE")


class Permissions(TempCase):
    def test_a_tool_outside_the_genome_ends_the_cycle_in_denied(self):
        h, script = self.harness([verified("classifica", tool="invia_messaggio", tool_args={"testo": "ciao"})])
        state = h.tick()
        self.assertEqual((state.status, state.reason), ("DENIED", "DENIED"))
        self.assertEqual(script.sent, [])
        self.assertEqual(h.store.last().payload["denied_tool"], "invia_messaggio")
        self.assertEqual(h.store.last().channel, "HARNESS")

    def test_a_declared_capability_needs_a_registered_tool(self):
        script_tools: dict = {}
        with self.assertRaises(HarnessError):
            Harness(self.store(), None, None, None, genome=default_genome(), tools=script_tools)


class Failures(TempCase):
    def test_an_adapter_error_goes_to_review_instead_of_being_guessed(self):
        h, _ = self.harness([])  # copione vuoto: l'esecutore solleva un errore
        state = h.tick()
        self.assertEqual((state.status, state.reason), ("REVIEW", "UNCLEAR"))
        self.assertIn("copione esaurito", h.store.last().payload["error"])

    def test_an_interrupted_action_is_not_blindly_repeated(self):
        h, _ = self.harness([verified("classifica", crash=True)])
        with self.assertRaises(SimulatedCrash):
            h.tick()
        self.assertEqual(kinds(h.store), ["START", "INTENT"])
        again, _ = self.harness([verified("classifica")], store=h.store)
        state = again.tick()
        self.assertEqual((state.status, state.reason), ("REVIEW", "UNCLEAR"))
        self.assertEqual(kinds(h.store), ["START", "INTENT", "CONTROL"])

    def test_an_interrupted_idempotent_action_is_repeated_once(self):
        h, _ = self.harness([verified("classifica", crash=True)], idempotent=True)
        with self.assertRaises(SimulatedCrash):
            h.tick()
        again, _ = self.harness(TWO_STEPS, store=h.store, idempotent=True)
        self.assertEqual(again.run().status, "DONE")
        self.assertEqual(kinds(h.store), ["START", "INTENT", "OUTCOME", "INTENT", "OUTCOME"])
        self.assertEqual(again.audit(), [])

    def test_a_recorded_outcome_is_never_applied_twice(self):
        h, _ = self.harness(TWO_STEPS)
        h.tick()
        rows = h.store.records()
        replay = h._outcome(rows[1].seq, 1, "ENV", "VERIFIED", {"cost": {}})
        self.assertEqual(replay, h.state)
        self.assertEqual(len(h.store.records()), len(rows))


class Persistence(TempCase):
    def test_a_cycle_resumed_by_a_new_process_ends_like_an_uninterrupted_one(self):
        steps = [{"goal": "classifica", "event": "GAP"}, verified("verifica_campo"),
                 verified("classifica"), verified("confronta"), verified("sintetizza")]
        first, _ = self.harness(steps)
        self.assertEqual(first.run(max_actions=2).status, "ACTIVE")
        first.store.close()
        second, _ = self.harness(steps, store=self.store())
        resumed = second.run()
        whole, _ = self.harness(steps, store=self.store(self.dir / "intero.sqlite"))
        self.assertEqual(resumed, whole.run())
        self.assertEqual(resumed.status, "DONE")
        self.assertEqual(second.audit(), [])

    def test_the_recorded_states_are_exactly_what_the_kernel_computes(self):
        h, _ = self.harness([{"event": "GAP"}, verified(), {"event": "NEW_EVIDENCE"}, verified()])
        h.run(max_actions=4)
        state = INITIAL
        for r in h.store.records():
            if r.event:
                state = step(h.genome, state, r.event)
        self.assertEqual(state, h.state)

    def test_reopening_with_a_different_genome_is_refused(self):
        h, _ = self.harness(TWO_STEPS)
        h.tick()
        other = genome_with_budget(tokens=1)
        with self.assertRaises(HarnessError):
            self.harness(TWO_STEPS, store=h.store, genome=other)

    def test_a_tampered_log_is_not_resumed(self):
        h, _ = self.harness(TWO_STEPS)
        h.tick()
        raw = sqlite3.connect(str(self.db))
        self.addCleanup(raw.close)
        raw.execute("DROP TRIGGER log_no_update")
        raw.execute("UPDATE log SET state = replace(state, '\"ticks\":1', '\"ticks\":0') WHERE seq = 3")
        raw.commit()
        self.assertTrue(audit(h.store))
        with self.assertRaises(HarnessError):
            self.harness(TWO_STEPS, store=h.store)

    def test_a_second_process_cannot_duplicate_an_action_in_flight(self):
        test = self
        calls = []

        class Intruded:
            """Mentre questa azione è in corso, un secondo processo prova ad avanzare il ciclo."""

            def act(self, goal, ctx):
                calls.append("primo")
                intruder, _ = test.harness([verified("classifica")], store=test.store(),
                                           actor=Recording())
                intruder.tick()
                return Observation("fatto", Cost(), {"step": 0})

        class Recording:
            def act(self, goal, ctx):
                calls.append("secondo")
                return Observation("fatto", Cost(), {"step": 0})

        h, _ = self.harness([verified("classifica")], actor=Intruded())
        state = h.tick()
        self.assertEqual(calls, ["primo"])           # il secondo processo non esegue nulla
        self.assertEqual(state.status, "REVIEW")     # e il ciclo va a revisione umana
        self.assertEqual(kinds(h.store).count("INTENT"), 1)
        self.assertEqual(h.audit(), [])


class RefusingStore:
    """Registro che rifiuta alcune scritture, come se un altro scrittore si intromettesse sempre."""

    def __init__(self, inner: Store, refuse=lambda kind: True) -> None:
        self._inner, self._refuse, self.refused = inner, refuse, 0

    def records(self):
        return self._inner.records()

    def last(self):
        return self._inner.last()

    def verify_chain(self):
        return self._inner.verify_chain()

    def append(self, **row):
        if self._refuse(row["kind"]):
            self.refused += 1
            raise ConcurrencyError("conflitto simulato")
        return self._inner.append(**row)


def write(store: Store, kind: str, *, event=None, state=None, payload=None, key=None):
    """Scrive una riga direttamente nel registro, con catena di hash valida."""
    last = store.last()
    return store.append(expected_seq=last.seq if last else 0, ts="2026-12-19T00:00:00+00:00", kind=kind,
                        channel="HARNESS", event=event, idem_key=key, payload=payload or {},
                        state=state if state is not None else state_to_dict(INITIAL))


def opening(genome=None, **changes):
    g = genome or default_genome()
    return {"genome": g.to_dict(), "digest": g.digest(), **changes}


class OpeningACycle(TempCase):
    def test_an_empty_log_is_not_a_cycle(self):
        with self.assertRaises(HarnessError):
            Cycle(self.store())
        with self.assertRaises(HarnessError):
            Harness(self.store(), None, None, None)  # nessun genoma con cui aprire

    def test_a_log_must_begin_with_an_opening(self):
        store = self.store()
        write(store, Kind.CONTROL, event="STOP")
        with self.assertRaises(HarnessError):
            Cycle(store)

    def test_the_stored_genome_must_be_valid(self):
        for payload in ({"genome": {"x": 1}}, {}):
            with self.subTest(payload=payload):
                store = self.store(self.dir / f"g{len(payload)}.sqlite")
                write(store, Kind.START, payload=payload)
                with self.assertRaises(HarnessError):
                    Cycle(store)
                self.assertTrue(any("genoma registrato non valido" in p for p in audit(store)))

    def test_reopening_needs_the_tools_the_genome_declares(self):
        h, script = self.harness(TWO_STEPS)
        h.tick()
        with self.assertRaises(HarnessError):
            Harness(h.store, script.actor, script.classifier, script.validator, tools={})


class Audit(TempCase):
    def test_an_empty_log_is_reported(self):
        self.assertEqual(audit(self.store()), ["registro vuoto"])

    def test_a_clean_log_has_no_problems(self):
        store = self.store()
        write(store, Kind.START, payload=opening())
        write(store, Kind.CONTROL, event="STOP", state=state_to_dict(step(default_genome(), INITIAL, "STOP")))
        self.assertEqual(audit(store), [])

    def test_a_state_the_kernel_would_not_compute_is_reported_even_with_a_valid_chain(self):
        store = self.store()
        write(store, Kind.START, payload=opening())
        write(store, Kind.CONTROL, event="STOP")  # stato registrato: ancora ACTIVE
        self.assertEqual(store.verify_chain(), [])
        problems = audit(store)
        self.assertEqual(len(problems), 1)
        self.assertIn("riga 2", problems[0])
        self.assertIn("differisce", problems[0])

    def test_a_second_opening_is_reported(self):
        store = self.store()
        write(store, Kind.START, payload=opening())
        write(store, Kind.START, payload=opening())
        self.assertEqual(len(audit(store)), 1)
        self.assertIn("seconda apertura", audit(store)[0])

    def test_a_genome_that_does_not_match_its_digest_is_reported(self):
        store = self.store()
        write(store, Kind.START, payload=opening(digest="0" * 64))
        self.assertEqual(len(audit(store)), 1)
        self.assertIn("impronta del genoma", audit(store)[0])

    def test_a_wrong_initial_state_is_reported(self):
        store = self.store()
        stopped = state_to_dict(step(default_genome(), INITIAL, "STOP"))
        write(store, Kind.START, payload=opening(), state=stopped)
        self.assertTrue(any("stato iniziale" in p for p in audit(store)))


class CommandsWithoutEffect(TempCase):
    def test_they_leave_no_rows(self):
        h, _ = self.harness(TWO_STEPS)
        h.operator("PAUSE")
        rows = len(h.store.records())
        self.assertEqual(h.operator("PAUSE").status, "PAUSED")
        self.assertEqual(len(h.store.records()), rows)
        h.operator("STOP")
        rows = len(h.store.records())
        self.assertEqual(h.operator("STOP").status, "STOPPED")
        self.assertEqual(h.operator("PAUSE").status, "STOPPED")
        self.assertEqual(len(h.store.records()), rows)

    def test_a_command_with_effect_leaves_exactly_one(self):
        h, _ = self.harness(TWO_STEPS)
        h.operator("STOP")
        last = h.store.last()
        self.assertEqual(kinds(h.store), ["START", "CONTROL"])
        self.assertEqual((last.channel, last.event, last.state["status"]), ("OPERATOR", "STOP", "STOPPED"))


class GivingUp(TempCase):
    """Se il registro non accetta scritture, l'harness si arrende con un errore: non prosegue alla cieca."""

    def test_a_command_gives_up(self):
        h, _ = self.harness(TWO_STEPS)
        real = h.store
        h.store = RefusingStore(real)
        with self.assertRaises(ConcurrencyError):
            h.operator("STOP")
        self.assertGreater(h.store.refused, 1)
        self.assertEqual(kinds(real), ["START"])

    def test_an_action_does_not_start(self):
        h, script = self.harness(TWO_STEPS)
        real = h.store
        h.store = RefusingStore(real)
        with self.assertRaises(ConcurrencyError):
            h.tick()
        self.assertGreater(h.store.refused, 1)
        self.assertEqual(kinds(real), ["START"])

    def test_an_outcome_that_cannot_be_recorded_is_an_error(self):
        h, _ = self.harness(TWO_STEPS)
        real = h.store
        h.store = RefusingStore(real, lambda kind: kind == Kind.OUTCOME)
        with self.assertRaises(ConcurrencyError):
            h.tick()
        self.assertEqual(kinds(real), ["START", "INTENT"])

    def test_a_foreign_action_recorded_meanwhile_forbids_applying_ours(self):
        test = self

        class Overtaken:
            def act(self, goal, ctx):
                write(test.store(), Kind.INTENT, payload={"attempt": 99, "goal": "altro"}, key="intent:99")
                return Observation("fatto", Cost(), {"step": 0})

        h, _ = self.harness([verified("classifica")], actor=Overtaken())
        with self.assertRaises(ConcurrencyError):
            h.tick()
        self.assertEqual(kinds(h.store), ["START", "INTENT", "INTENT"])


class Plain:
    """Esecutore minimo: restituisce un'osservazione e annota ciò che l'harness gli passa."""

    def __init__(self, cost: Cost = Cost(), text="fatto") -> None:
        self.cost, self.text, self.seen = cost, text, []

    def act(self, goal, ctx):
        self.seen.append((goal, ctx.mission, ctx.stack, ctx.caution, ctx.attempt,
                          ctx.remaining_tokens, ctx.remaining_eur_micro))
        return Observation(self.text, self.cost, {"step": ctx.attempt - 1})


class Fixed:
    """Classificatore e validatore che restituiscono sempre la stessa cosa (o sollevano un errore)."""

    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result, self.error, self.calls = result, error, 0

    def _answer(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result

    def classify(self, goal, observation):
        return self._answer()

    def validate(self, goal, observation):
        return self._answer()


class WhatAdaptersSeeAndCost(TempCase):
    def test_the_actor_sees_goal_limits_and_what_is_left(self):
        g = genome_with_budget(tokens=300, eur_micro=1_000)
        actor = Plain(Cost(tokens=300, eur_micro=1_000))
        h, _ = self.harness([verified(), verified()], genome=g, actor=actor)
        self.assertEqual(h.run().status, "DONE")
        mission = g.mission
        self.assertEqual(actor.seen, [
            ("classifica", mission, ("classifica",), 0, 1, 300, 1_000),
            ("sintetizza", mission, ("sintetizza",), 0, 2, 0, 0),
        ])

    def test_classifier_and_validator_costs_are_counted(self):
        h, _ = self.harness([], actor=Plain(Cost(100, 1)),
                            classifier=Fixed(Classification("VERIFIED", 1.0, cost=Cost(7, 3))),
                            validator=Fixed(Validation("PASSED", ("prova",), cost=Cost(11, 5))))
        h.tick()
        self.assertEqual(h.spent(), Cost(118, 9))
        self.assertEqual(h.store.last().payload["cost"], {"tokens": 118, "eur_micro": 9})

    def test_the_validator_is_consulted_only_for_claimed_successes(self):
        validator = Fixed(error=AssertionError("non doveva essere chiamato"))
        h, _ = self.harness([], actor=Plain(), classifier=Fixed(Classification("GAP", 1.0)), validator=validator)
        state = h.tick()
        self.assertEqual((state.status, state.depth, validator.calls), ("ACTIVE", 1, 0))
        self.assertNotIn("validation", h.store.last().payload)

    def test_the_outcome_row_says_what_was_claimed_found_and_admitted(self):
        h, _ = self.harness([verified("classifica", confidence=0.9, rationale="criterio applicato")])
        h.tick()
        payload = h.store.last().payload
        self.assertEqual(payload["classification"],
                         {"event": "VERIFIED", "confidence": 0.9, "rationale": "criterio applicato"})
        self.assertEqual(payload["validation"], {"verdict": "PASSED", "evidence": ["prova"], "gaps": []})
        self.assertEqual((payload["resolved"], payload["goal"], payload["attempt"]), ("VERIFIED", "classifica", 1))
        self.assertNotIn("late", payload)
        self.assertNotIn("superseded", payload)

    def test_the_kill_switch_row_says_what_it_discarded(self):
        test = self

        class Touching(Plain):
            def act(self, goal, ctx):
                test.kill.write_text("stop", encoding="utf-8")
                return super().act(goal, ctx)

        h, _ = self.harness([verified()], actor=Touching())
        h.tick()
        payload = h.store.last().payload
        self.assertEqual(payload["superseded"], {"channel": "ENV", "event": "VERIFIED"})
        self.assertIn("kill switch", payload["note"])


class Failing:
    """Ruolo che solleva un errore, dichiarando o no che cosa ha già speso."""

    def __init__(self, error: Exception, cost=None) -> None:
        self.error = error
        if cost is not None:
            error.cost = cost

    def act(self, goal, ctx):
        raise self.error

    classify = validate = act


SPENT = Cost(tokens=40, eur_micro=7)


class SpendingDeclaredOnFailure(TempCase):
    def tick(self, name: str, **adapters):
        h, _ = self.harness([], store=self.store(self.dir / f"{name}.sqlite"), genome=default_genome(), **adapters)
        return h, h.tick()

    def test_a_failed_action_costs_what_it_declares(self):
        errors = {"negato": PermissionDenied("invia_messaggio"), "budget": BudgetExceeded("restano 3 token"),
                  "guasto": RuntimeError("guasto")}
        for name, error in errors.items():
            with self.subTest(error=name):
                h, _ = self.tick(name, actor=Failing(error, SPENT))
                self.assertEqual(h.spent(), SPENT)
                self.assertEqual(h.store.last().payload["cost"], {"tokens": 40, "eur_micro": 7})

    def test_an_error_that_declares_nothing_costs_nothing(self):
        for name, cost in (("niente", None), ("testo", "tanto"), ("numero", 40)):
            with self.subTest(cost=cost):
                h, state = self.tick(name, actor=Failing(RuntimeError("guasto"), cost))
                self.assertEqual((state.status, h.spent()), ("REVIEW", Cost()))

    def test_running_out_inside_an_action_ends_as_budget_not_as_an_error(self):
        h, state = self.tick("budget", actor=Failing(BudgetExceeded("restano 3 token"), SPENT))
        last = h.store.last()
        self.assertEqual((state.status, state.reason, state.ticks), ("BUDGET", "EXHAUSTED", 0))
        self.assertEqual((last.channel, last.event), ("HARNESS", "EXHAUSTED"))
        self.assertEqual(last.payload["note"], "budget esaurito durante l'azione: restano 3 token")
        self.assertNotIn("error", last.payload)
        self.assertNotIn("observation", last.payload)
        self.assertEqual(h.audit(), [])

    def test_a_denied_tool_is_still_a_denial_when_it_declares_a_cost(self):
        h, state = self.tick("negato", actor=Failing(PermissionDenied("invia_messaggio"), SPENT))
        self.assertEqual((state.status, h.store.last().payload["denied_tool"]), ("DENIED", "invia_messaggio"))
        self.assertNotIn("note", h.store.last().payload)

    def test_a_failed_evaluation_costs_what_it_declares_on_top_of_the_action(self):
        h, state = self.tick("classe", actor=Plain(Cost(5, 1)), classifier=Failing(RuntimeError("guasto"), SPENT))
        self.assertEqual((state.status, h.spent()), ("REVIEW", Cost(45, 8)))
        h, state = self.tick("verifica", actor=Plain(Cost(5, 1)),
                             classifier=Fixed(Classification("VERIFIED", 1.0, cost=Cost(2, 2))),
                             validator=Failing(RuntimeError("guasto"), SPENT))
        self.assertEqual((state.status, h.spent()), ("REVIEW", Cost(47, 10)))


class WhatAnActionRead(TempCase):
    def test_the_outcome_row_lists_every_reading_with_its_fingerprint(self):
        h, _ = self.harness([verified("classifica", tool="leggi_scheda", tool_args={"nome": "A"})])
        h.tick()
        text = "scheda fittizia A"
        self.assertEqual(h.store.last().payload["tool_log"], [{
            "tool": "leggi_scheda", "args": {"nome": "A"}, "chars": len(text),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }])

    def test_an_action_that_reads_nothing_has_an_empty_list(self):
        h, _ = self.harness([verified("classifica")])
        h.tick()
        self.assertEqual((h.store.last().payload["tool_log"], h.store.last().payload["tools"]), ([], []))

    def test_the_list_is_kept_when_the_action_fails(self):
        class ReadThenFail:
            def act(self, goal, ctx):
                ctx.gate.call("leggi_scheda", nome="A")
                raise RuntimeError("guasto")

        h, _ = self.harness([], actor=ReadThenFail())
        h.tick()
        self.assertEqual([e["tool"] for e in h.store.last().payload["tool_log"]], ["leggi_scheda"])


class TheGate(unittest.TestCase):
    def gate(self, **tools):
        return ToolGate(tuple(tools), tools)

    def test_a_granted_call_is_logged_with_what_it_returned(self):
        gate = self.gate(leggi=lambda nome: {"campo": "è"})
        self.assertEqual(gate.call("leggi", nome="alfa"), {"campo": "è"})
        text = '{"campo": "è"}'
        self.assertEqual(gate.log, [{"tool": "leggi", "args": {"nome": "alfa"}, "chars": len(text),
                                     "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}])
        self.assertEqual(gate.calls, ["leggi"])

    def test_a_failing_tool_is_logged_with_the_kind_of_error(self):
        def broken(nome):
            raise LookupError(nome)

        gate = self.gate(leggi=broken)
        with self.assertRaises(LookupError):
            gate.call("leggi", nome="alfa")
        self.assertEqual(gate.log, [{"tool": "leggi", "args": {"nome": "alfa"}, "error": "LookupError"}])

    def test_a_denied_call_is_not_logged_and_does_not_run(self):
        ran = []
        gate = ToolGate(("leggi",), {"leggi": lambda: "x", "invia": lambda: ran.append(1)})
        with self.assertRaises(PermissionDenied) as caught:
            gate.call("invia")
        self.assertEqual((caught.exception.tool, gate.log, gate.calls, ran), ("invia", [], [], []))

    def test_arguments_that_are_not_json_are_logged_as_text(self):
        odd = object()
        gate = self.gate(leggi=lambda cosa: "x")
        gate.call("leggi", cosa=odd)
        self.assertEqual(gate.log[0]["args"], {"cosa": repr(odd)})

    def test_declared_cost_reads_only_a_real_cost(self):
        error = RuntimeError("guasto")
        self.assertEqual(declared_cost(error), Cost())
        error.cost = SPENT
        self.assertEqual(declared_cost(error), SPENT)
        error.cost = {"tokens": 40}
        self.assertEqual(declared_cost(error), Cost())


class MisbehavingAdapters(TempCase):
    def test_a_classifier_error_goes_to_review(self):
        h, _ = self.harness([], actor=Plain(Cost(5, 0)), classifier=Fixed(error=RuntimeError("guasto")))
        state = h.tick()
        payload = h.store.last().payload
        self.assertEqual((state.status, state.reason), ("REVIEW", "UNCLEAR"))
        self.assertIn("valutazione: RuntimeError: guasto", payload["error"])
        self.assertEqual(payload["cost"]["tokens"], 5)  # ciò che era già stato speso resta contato

    def test_a_validator_error_goes_to_review(self):
        h, _ = self.harness([], actor=Plain(), classifier=Fixed(Classification("VERIFIED", 1.0)),
                            validator=Fixed(error=RuntimeError("guasto")))
        state = h.tick()
        self.assertEqual((state.status, state.reason), ("REVIEW", "UNCLEAR"))
        self.assertIn("valutazione", h.store.last().payload["error"])

    def test_values_of_the_wrong_type_are_recorded_instead_of_crashing(self):
        odd = object()
        h, _ = self.harness([], actor=Plain(text=odd),
                            classifier=Fixed(Classification(event=odd, confidence={1, 2}, rationale=None)))
        state = h.tick()
        payload = h.store.last().payload
        self.assertEqual((state.status, state.reason), ("INVALID", "UNKNOWN"))
        self.assertEqual(payload["observation"], repr(odd))
        self.assertEqual(payload["classification"], {"event": repr(odd), "confidence": repr({1, 2}), "rationale": "None"})
        self.assertEqual(h.audit(), [])

    def test_an_odd_verdict_earns_no_credit(self):
        odd = object()
        h, _ = self.harness([], actor=Plain(), classifier=Fixed(Classification("VERIFIED", 1.0)),
                            validator=Fixed(Validation(verdict=odd, evidence=("prova", 7))))
        state = h.tick()
        self.assertEqual((state.status, h.store.last().event), ("ACTIVE", "UNVERIFIED"))
        self.assertEqual(h.store.last().payload["validation"],
                         {"verdict": repr(odd), "evidence": ["prova", "7"], "gaps": []})

    def test_an_interrupted_action_of_an_actor_that_says_nothing_about_repetition_goes_to_review(self):
        class Crashing:
            def act(self, goal, ctx):
                raise SimulatedCrash()

        h, _ = self.harness([verified()], actor=Crashing())
        with self.assertRaises(SimulatedCrash):
            h.tick()
        plain = Plain()
        again, _ = self.harness([verified()], store=h.store, actor=plain)
        state = again.tick()
        self.assertEqual((state.status, state.reason, plain.seen), ("REVIEW", "UNCLEAR", []))


if __name__ == "__main__":
    unittest.main()
