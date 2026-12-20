"""Adattatori inclusi: copione deterministico e staffetta manuale.

Nessuno dei due chiama un modello o la rete.
- `Scripted` riproduce un copione JSON: serve per test, dimostrazioni e repliche.
- `Manual*` chiede a una persona di incollare la risposta dell'agente e di classificarla:
  è il modo di usare l'harness con un agente ospitato che non ha un'interfaccia
  programmabile, lasciando al codice stato, budget e arresto.

Un adattatore per un modello vero deve solo rispettare i protocolli in `contracts.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .contracts import ActionContext, Classification, Cost, Observation, Validation, Verdict
from .gating import ADMITTED, Channel
from .genome import eur_to_micro


class ScriptError(Exception):
    """Il copione non corrisponde a ciò che il ciclo sta chiedendo."""


class SimulatedCrash(BaseException):
    """Interruzione simulata del processo durante un'azione (solo per le prove)."""


class Scripted:
    """Copione: una voce per ogni azione, nell'ordine in cui verranno eseguite.

    Campi di una voce (tutti facoltativi tranne `event`):
      goal         obiettivo atteso; se non coincide con quello corrente l'azione fallisce
      tool, tool_args  strumento da chiamare attraverso il varco dei permessi
      observation  testo dell'osservazione
      event, confidence, rationale   ciò che dichiara il classificatore
      verdict, evidence, gaps        ciò che trova il validatore (solo se event=VERIFIED)
      tokens, eur  costo dell'azione
      crash        true per simulare un'interruzione dopo la registrazione dell'intento
    """

    def __init__(self, steps: list[dict[str, Any]], *, cards: dict[str, str] | None = None,
                 idempotent: bool = False) -> None:
        if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
            raise ScriptError("il copione deve essere una lista di voci")
        self.steps = steps
        self.cards = dict(cards or {})
        self.sent: list[str] = []
        self._idempotent = idempotent
        self.actor = _ScriptedActor(self)
        self.classifier = _ScriptedClassifier(self)
        self.validator = _ScriptedValidator(self)

    @classmethod
    def from_file(cls, path: str | Path) -> "Scripted":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ScriptError(f"impossibile leggere il copione {path}: {exc}") from exc
        if not isinstance(data, dict) or "steps" not in data:
            raise ScriptError("il copione deve essere un oggetto JSON con la chiave 'steps'")
        return cls(data["steps"], cards=data.get("cards"), idempotent=bool(data.get("idempotent", False)))

    def tools(self) -> dict[str, Callable[..., Any]]:
        """Strumenti fittizi. Che siano registrati non significa che siano concessi."""
        return {"leggi_scheda": self._read_card, "invia_messaggio": self._send_message}

    def _read_card(self, nome: str = "") -> str:
        return self.cards.get(nome, f"(scheda '{nome}' non trovata)")

    def _send_message(self, testo: str = "") -> str:
        self.sent.append(testo)
        return "inviato"


class _ScriptedActor:
    def __init__(self, script: Scripted) -> None:
        self._script = script

    def idempotent(self, goal: str) -> bool:
        return self._script._idempotent

    def act(self, goal: str, ctx: ActionContext) -> Observation:
        index = ctx.attempt - 1
        if index >= len(self._script.steps):
            raise ScriptError("copione esaurito")
        entry = self._script.steps[index]
        if "goal" in entry and entry["goal"] != goal:
            raise ScriptError(f"copione disallineato: voce per {entry['goal']!r}, obiettivo corrente {goal!r}")
        text = str(entry.get("observation", ""))
        if "tool" in entry:
            result = ctx.gate.call(entry["tool"], **entry.get("tool_args", {}))
            text = f"{text}\n[{entry['tool']}] {result}".strip()
        if entry.get("crash"):
            raise SimulatedCrash()
        cost = Cost(int(entry.get("tokens", 0)), eur_to_micro(entry.get("eur", 0)))
        return Observation(text=text, cost=cost, meta={"step": index})


class _ScriptedClassifier:
    def __init__(self, script: Scripted) -> None:
        self._script = script

    def classify(self, goal: str, observation: Observation) -> Classification:
        entry = self._script.steps[observation.meta["step"]]
        return Classification(event=entry.get("event"), confidence=entry.get("confidence", 1.0),
                              rationale=str(entry.get("rationale", "")))


class _ScriptedValidator:
    def __init__(self, script: Scripted) -> None:
        self._script = script

    def validate(self, goal: str, observation: Observation) -> Validation:
        entry = self._script.steps[observation.meta["step"]]
        return Validation(verdict=entry.get("verdict", Verdict.NOT_PROVEN),
                          evidence=tuple(entry.get("evidence", ())), gaps=tuple(entry.get("gaps", ())))


# -- staffetta manuale -------------------------------------------------------------
def _read_block(ask: Callable[[str], str]) -> str:
    lines = []
    while True:
        line = ask("> ")
        if line == "":
            return "\n".join(lines)
        lines.append(line)


class ManualActor:
    """Mostra l'obiettivo e chiede di incollare la risposta dell'agente."""

    def __init__(self, ask: Callable[[str], str] = input, show: Callable[[str], None] = print) -> None:
        self._ask, self._show = ask, show

    def act(self, goal: str, ctx: ActionContext) -> Observation:
        self._show("")
        self._show(f"=== Azione {ctx.attempt} ===")
        self._show(f"Missione: {ctx.mission}")
        self._show(f"Obiettivo corrente: {goal}   (pila: {' > '.join(ctx.stack)})   prudenza: {ctx.caution}")
        self._show("Incolla la risposta dell'agente. Una riga vuota per terminare.")
        text = _read_block(self._ask)
        # stima grossolana: circa 4 caratteri per token, nessun costo in euro
        return Observation(text=text, cost=Cost(tokens=len(text) // 4))


class ManualClassifier:
    def __init__(self, ask: Callable[[str], str] = input, show: Callable[[str], None] = print) -> None:
        self._ask, self._show = ask, show

    def classify(self, goal: str, observation: Observation) -> Classification:
        self._show("Classe dell'esito: " + " ".join(sorted(ADMITTED[Channel.ENV])))
        return Classification(event=self._ask("> ").strip().upper(), confidence=1.0,
                              rationale="classificazione manuale")


class ManualValidator:
    def __init__(self, ask: Callable[[str], str] = input, show: Callable[[str], None] = print) -> None:
        self._ask, self._show = ask, show

    def validate(self, goal: str, observation: Observation) -> Validation:
        self._show("Verifica indipendente: PASSED (solo se non manca nulla di obbligatorio), NOT_PROVEN o REFUTED")
        verdict = self._ask("> ").strip().upper()
        self._show("Evidenze a sostegno, una per riga. Una riga vuota per terminare.")
        evidence = tuple(line for line in _read_block(self._ask).split("\n") if line.strip())
        return Validation(verdict=verdict, evidence=evidence)
