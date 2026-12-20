"""Strumenti comuni ai test."""
from __future__ import annotations

import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from dcek.adapters import Scripted
from dcek.genome import Budget, Genome, default_genome
from dcek.harness import Harness
from dcek.llm import Reply, Stop, ToolCall
from dcek.store import Store


def verified(goal: str | None = None, **extra: Any) -> dict[str, Any]:
    """Voce di copione: successo confermato dal validatore con un'evidenza."""
    entry: dict[str, Any] = {"event": "VERIFIED", "verdict": "PASSED", "evidence": ["prova"], "tokens": 100}
    if goal:
        entry["goal"] = goal
    entry.update(extra)
    return entry


def fake_clock():
    counter = itertools.count(1)
    return lambda: f"2026-12-19T00:00:{next(counter):02d}+00:00"


def genome_with_budget(**budget: int) -> Genome:
    base = default_genome()
    return Genome(target=base.target, mission=base.mission, stages=base.stages, repairs=base.repairs,
                  max_steps=base.max_steps, max_caution=base.max_caution, max_retries=base.max_retries,
                  capabilities=base.capabilities, budget=Budget(**budget), min_confidence=base.min_confidence)


# -- un modello finto, per provare l'adattatore senza rete -----------------------------
def says(text: str, *, stop: str = Stop.END, detail: str = "") -> Reply:
    """Risposta di testo da 100 token in ingresso e 50 in uscita."""
    return Reply(text=text, stop=stop, input_tokens=100, output_tokens=50, detail=detail)


def judged(data: Any, *, stop: str = Stop.END) -> Reply:
    """Risposta strutturata di classificatore o validatore."""
    return says(json.dumps(data, ensure_ascii=False), stop=stop)


def read(n: int, card: str) -> ToolCall:
    return ToolCall(f"id{n}", "leggi_scheda", {"nome": card})


def wants(*calls: ToolCall) -> Reply:
    """Il modello chiede uno o più strumenti."""
    return Reply(calls=calls, stop=Stop.TOOL, input_tokens=100, output_tokens=50)


class Script:
    """Modello finto: restituisce le risposte nell'ordine dato e annota ciò che riceve.

    Una voce può essere una risposta, un'eccezione da sollevare, oppure una funzione
    senza argomenti che produce l'una o l'altra al momento della chiamata.
    """

    def __init__(self, *replies: Any) -> None:
        self.replies, self.sessions, self.checked = list(replies), [], 0

    def check(self) -> None:
        self.checked += 1

    def session(self, system, *, tools=(), schema=None):
        session = _Session(self, system, tuple(tools), schema)
        self.sessions.append(session)
        return session

    @property
    def calls(self) -> int:
        return sum(len(s.turns) for s in self.sessions)


class _Session:
    def __init__(self, owner, system, tools, schema) -> None:
        self.owner, self.system, self.tools, self.schema, self.turns = owner, system, tools, schema, []

    def ask(self, text, *, max_tokens):
        self.turns.append(("ask", text, max_tokens))
        return self._next()

    def submit(self, results, *, max_tokens):
        self.turns.append(("submit", tuple(results), max_tokens))
        return self._next()

    def _next(self):
        item = self.owner.replies.pop(0)
        if callable(item):
            item = item()
        if isinstance(item, BaseException):
            raise item
        return item


class TempCase(unittest.TestCase):
    """Ogni test ha una cartella temporanea e chiude i registri che apre."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="dcek_test_"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.db = self.dir / "ciclo.sqlite"
        self.kill = self.dir / "ciclo.sqlite.STOP"

    def store(self, path: Path | None = None) -> Store:
        store = Store(path or self.db)
        self.addCleanup(store.close)
        return store

    def harness(self, steps: list[dict[str, Any]], *, genome: Genome | None = None, store: Store | None = None,
                idempotent: bool = False, **adapters: Any) -> tuple[Harness, Scripted]:
        script = Scripted(steps, cards={"A": "scheda fittizia A"}, idempotent=idempotent)
        store = store or self.store()
        if genome is None and not store.records():
            genome = default_genome()
        harness = Harness(
            store,
            adapters.get("actor", script.actor),
            adapters.get("classifier", script.classifier),
            adapters.get("validator", script.validator),
            genome=genome, tools=script.tools(), kill_switch=self.kill, clock=fake_clock(),
        )
        return harness, script
