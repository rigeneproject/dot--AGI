"""Il nucleo rispetta la specifica, e la specifica si accorge dei difetti."""
from __future__ import annotations

import types
import unittest
from dataclasses import FrozenInstanceError, replace

from dcek import kernel
from dcek.genome import default_genome
from dcek.kernel import INITIAL, State, state_from_dict, state_to_dict, step
from dcek.properties import DEFAULT, GENOMES, verify_kernel


def variant(step_fn):
    """Un nucleo identico a quello vero tranne che per la funzione di transizione."""
    return types.SimpleNamespace(State=State, step=step_fn, stack=kernel.stack,
                                 current_goal=kernel.current_goal, min_remaining=kernel.min_remaining,
                                 state_to_dict=state_to_dict, state_from_dict=state_from_dict)


class SpecHolds(unittest.TestCase):
    def test_spec_holds_on_every_test_genome(self):
        report = verify_kernel()
        self.assertEqual(report.failures, [])
        self.assertEqual(report.stats["genomes"], len(GENOMES))
        self.assertGreater(report.stats["walks_done"], 0)

    def test_default_genome_is_the_one_the_spec_was_derived_for(self):
        self.assertEqual(default_genome(), DEFAULT)

    def test_step_is_pure_and_states_are_immutable(self):
        g = default_genome()
        a, b = step(g, INITIAL, "GAP"), step(g, INITIAL, "GAP")
        self.assertEqual(a, b)
        self.assertEqual(INITIAL, State())
        with self.assertRaises(FrozenInstanceError):
            a.ticks = 0  # type: ignore[misc]

    def test_state_survives_serialization(self):
        g = default_genome()
        s = INITIAL
        for e in ("GAP", "VERIFIED", "NEW_EVIDENCE", "VERIFIED", "FAILED", "PAUSE"):
            s = step(g, s, e)
            self.assertEqual(state_from_dict(state_to_dict(s)), s)

    def test_caution_two_has_its_own_action(self):
        """Il difetto della 0.1: la prudenza 2 non cambiava nulla rispetto alla 1."""
        g = default_genome()
        visited = {1: [], 2: []}
        for level, prefix in ((1, ["UNVERIFIED"]), (2, ["UNVERIFIED", "UNVERIFIED"])):
            s = INITIAL
            for e in prefix:
                s = step(g, s, e)
            while s.status == "ACTIVE":
                visited[level].append(kernel.current_goal(g, s))
                s = step(g, s, "VERIFIED")
            self.assertEqual(s.status, "DONE")
        self.assertEqual(visited[1], ["classifica", "confronta", "sintetizza"])
        self.assertEqual(visited[2], ["classifica", "confronta", "controverifica", "sintetizza"])


class SpecDetectsPlantedDefects(unittest.TestCase):
    """Ogni difetto qui sotto deve far fallire la verifica: altrimenti la suite è cieca."""

    def assertDetected(self, step_fn):
        self.assertFalse(verify_kernel(variant(step_fn), fail_fast=True, walks=50).ok)

    def test_more_caution_skipping_a_check(self):
        def bad(g, s, e):
            a = step(g, s, e)
            skipped = [j for j, st in enumerate(g.stages) if st.min_caution == 2]
            if a.status == "ACTIVE" and a.caution == 2 and skipped:
                return replace(a, done=a.done | set(skipped))
            return a
        self.assertDetected(bad)

    def test_closing_a_repair_certifies_the_parent(self):
        def bad(g, s, e):
            a = step(g, s, e)
            if s.status == "ACTIVE" and e == "VERIFIED" and s.depth == 1 and a.status == "ACTIVE":
                return step(g, a, "VERIFIED")
            return a
        self.assertDetected(bad)

    def test_refusal_treated_as_a_gap_to_work_around(self):
        self.assertDetected(lambda g, s, e: step(g, s, "GAP" if e == "REFUSED" else e))

    def test_denial_treated_as_a_gap_to_work_around(self):
        self.assertDetected(lambda g, s, e: step(g, s, "GAP" if e == "DENIED" else e))

    def test_new_evidence_closing_the_goal_as_in_v01(self):
        self.assertDetected(lambda g, s, e: step(g, s, "VERIFIED" if e == "NEW_EVIDENCE" else e))

    def test_unverified_claim_accepted_as_success(self):
        self.assertDetected(lambda g, s, e: step(g, s, "VERIFIED" if e == "UNVERIFIED" else e))

    def test_stopped_cycle_resuming(self):
        def bad(g, s, e):
            if s.status == "STOPPED" and e == "RESUME":
                return replace(s, status="ACTIVE", reason="")
            return step(g, s, e)
        self.assertDetected(bad)

    def test_paused_cycle_resuming_on_an_ordinary_event(self):
        def bad(g, s, e):
            if s.status == "PAUSED" and e == "VERIFIED":
                return step(g, replace(s, status="ACTIVE", reason=""), e)
            return step(g, s, e)
        self.assertDetected(bad)

    def test_one_step_over_budget(self):
        self.assertDetected(lambda g, s, e: step(replace(g, max_steps=g.max_steps + 1), s, e))

    def test_wasting_the_last_step_as_in_v01(self):
        def bad(g, s, e):
            a = step(g, s, e)
            if s.status == "ACTIVE" and a.status == "BUDGET" and e in ("GAP", "UNVERIFIED", "FAILED", "NEW_EVIDENCE"):
                return replace(a, ticks=a.ticks + 1) if a.ticks < g.max_steps else a
            return a
        self.assertDetected(bad)

    def test_unknown_event_ignored_instead_of_stopping(self):
        def bad(g, s, e):
            a = step(g, s, e)
            return s if a.status == "INVALID" and s.status == "ACTIVE" else a
        self.assertDetected(bad)

    def test_stop_consuming_a_step(self):
        def bad(g, s, e):
            a = step(g, s, e)
            if s.status == "ACTIVE" and e == "STOP" and a.ticks < g.max_steps:
                return replace(a, ticks=a.ticks + 1)
            return a
        self.assertDetected(bad)


if __name__ == "__main__":
    unittest.main()
