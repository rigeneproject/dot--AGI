"""Contratti tra harness e adattatori.

L'harness chiama tre ruoli distinti, che possono essere un modello, un programma o una
persona. Nessuno dei tre può cambiare lo stato del ciclo: restituiscono dati, e le
regole in `gating.py` decidono quale evento arriva al nucleo.

- Actor:      esegue l'obiettivo corrente e restituisce un'osservazione.
- Classifier: assegna all'osservazione una classe di evento.
- Validator:  verifica in modo indipendente se il criterio dell'obiettivo è soddisfatto.

Un adattatore può fallire dopo aver già speso: in quel caso mette la spesa nell'attributo
`cost` dell'eccezione che solleva, e l'harness la contabilizza comunque.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol


@dataclass(frozen=True)
class Cost:
    tokens: int = 0
    eur_micro: int = 0

    def __post_init__(self) -> None:
        for name in ("tokens", "eur_micro"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"costo non valido: {name}={value!r} (serve un intero >= 0)")

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(self.tokens + other.tokens, self.eur_micro + other.eur_micro)


class Verdict:
    PASSED = "PASSED"          # criterio soddisfatto, con evidenze
    NOT_PROVEN = "NOT_PROVEN"  # nessuna prova sufficiente
    REFUTED = "REFUTED"        # la verifica contraddice il risultato dichiarato


@dataclass(frozen=True)
class Observation:
    text: str
    cost: Cost = Cost()
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Classification:
    event: Any
    confidence: Any = 1.0
    rationale: str = ""
    cost: Cost = Cost()


@dataclass(frozen=True)
class Validation:
    verdict: Any
    evidence: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    cost: Cost = Cost()


class PermissionDenied(Exception):
    """Lo strumento richiesto non è tra le capacità concesse dal genoma."""

    def __init__(self, tool: str) -> None:
        super().__init__(f"strumento non autorizzato: {tool}")
        self.tool = tool


class BudgetExceeded(Exception):
    """Il budget residuo comunicato all'adattatore non basta per proseguire l'azione."""


def declared_cost(exc: BaseException) -> Cost:
    """Spesa che un adattatore dichiara di aver già sostenuto quando solleva un'eccezione."""
    cost = getattr(exc, "cost", None)
    return cost if isinstance(cost, Cost) else Cost()


def as_text(value: Any) -> str:
    """Testo di un risultato: così com'è se è già testo, altrimenti in JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=repr)


def fingerprint(text: str) -> str:
    """Impronta SHA-256 di un testo: la stessa nel registro e nell'elenco delle fonti attese."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def has_content(value: Any) -> bool:
    """Vero se è un testo con almeno una lettera o una cifra.

    Spazi, caratteri invisibili e sola punteggiatura non dicono nulla: non sono una prova.
    """
    return isinstance(value, str) and any(ch.isalnum() for ch in value)


class ToolGate:
    """Unico punto di accesso agli strumenti: concede solo le capacità del genoma.

    `log` descrive ogni chiamata concessa: strumento, argomenti e impronta del risultato.
    Finisce nel registro, così si può ricontrollare che cosa un'azione ha letto davvero.
    """

    def __init__(self, capabilities: tuple[str, ...], tools: Mapping[str, Callable[..., Any]]) -> None:
        self._capabilities = frozenset(capabilities)
        self._tools = dict(tools)
        self.calls: list[str] = []
        self.log: list[dict[str, Any]] = []

    def call(self, name: str, /, **kwargs: Any) -> Any:
        if name not in self._capabilities:
            raise PermissionDenied(name)
        self.calls.append(name)
        entry: dict[str, Any] = {"tool": name, "args": json.loads(as_text(kwargs))}
        self.log.append(entry)
        try:
            result = self._tools[name](**kwargs)
        except Exception as exc:
            entry["error"] = type(exc).__name__
            raise
        text = as_text(result)
        entry["chars"] = len(text)
        entry["sha256"] = fingerprint(text)
        return result


@dataclass(frozen=True)
class ActionContext:
    mission: str
    stack: tuple[str, ...]
    caution: int
    attempt: int
    remaining_tokens: int
    remaining_eur_micro: int
    gate: ToolGate


class Actor(Protocol):
    def act(self, goal: str, ctx: ActionContext) -> Observation: ...


class Classifier(Protocol):
    def classify(self, goal: str, observation: Observation) -> Classification: ...


class Validator(Protocol):
    def validate(self, goal: str, observation: Observation) -> Validation: ...
