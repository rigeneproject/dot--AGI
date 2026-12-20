"""Genoma digitale: i parametri strutturali di un ciclo, immutabili e validati.

Un `Genome` non valido non può esistere: la validazione avviene alla costruzione.
Tutti i limiti usati dal nucleo e dall'harness sono letti da qui, mai scritti a mano
nel codice o nei test.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import cached_property
from pathlib import Path
from typing import Any

MICRO = 1_000_000  # 1 EUR = 1.000.000 micro-euro (interi, niente virgola mobile)


class GenomeError(ValueError):
    """Genoma non valido."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def eur_to_micro(value: Any) -> int:
    """Converte un importo in euro (stringa o numero) in micro-euro interi."""
    if isinstance(value, bool):
        raise GenomeError(f"importo in euro non valido: {value!r}")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise GenomeError(f"importo in euro non valido: {value!r}") from exc
    if not amount.is_finite():
        raise GenomeError(f"importo in euro non valido: {value!r}")
    micro = amount * MICRO
    if micro != micro.to_integral_value() or micro < 0:
        raise GenomeError(f"importo in euro non valido (max 6 decimali, non negativo): {value!r}")
    return int(micro)


def micro_to_eur(micro: int) -> str:
    return f"{Decimal(micro) / MICRO:.6f}"


@dataclass(frozen=True)
class Stage:
    """Uno stadio della pipeline principale.

    min_caution: lo stadio è obbligatorio quando la prudenza è >= a questo valore.
    reconciles:  lo stadio riconcilia le nuove evidenze (al più uno per genoma).
    """

    name: str
    min_caution: int = 0
    reconciles: bool = False


@dataclass(frozen=True)
class Budget:
    """Tetto di spesa del ciclo e riserva minima richiesta per iniziare un'azione."""

    tokens: int = 0
    eur_micro: int = 0
    reserve_tokens: int = 0
    reserve_eur_micro: int = 0


_KEYS = {
    "version", "target", "mission", "stages", "repairs", "max_steps", "max_caution",
    "max_retries", "capabilities", "budget", "min_confidence",
}
_REQUIRED = {"target", "mission", "stages", "repairs", "max_steps", "max_caution", "max_retries"}
_STAGE_KEYS = {"name", "min_caution", "reconciles"}
_BUDGET_KEYS = {"tokens", "eur", "reserve_tokens", "reserve_eur"}


@dataclass(frozen=True)
class Genome:
    target: str
    mission: str
    stages: tuple[Stage, ...]
    repairs: tuple[str, ...]
    max_steps: int
    max_caution: int
    max_retries: int
    capabilities: tuple[str, ...] = ()
    budget: Budget = Budget()
    min_confidence: float = 0.0
    version: str = "0.2"

    def __post_init__(self) -> None:
        problems = self.problems()
        if problems:
            raise GenomeError("; ".join(problems))

    # -- validazione ---------------------------------------------------------
    def problems(self) -> list[str]:
        p: list[str] = []
        for name in ("version", "target", "mission"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                p.append(f"{name}: serve una stringa non vuota")
        if not isinstance(self.stages, tuple) or not self.stages:
            return p + ["stages: serve una tupla non vuota di Stage"]
        if not all(isinstance(s, Stage) for s in self.stages):
            return p + ["stages: ogni elemento deve essere uno Stage"]
        for s in self.stages:
            if not isinstance(s.name, str) or not s.name:
                p.append("stages: nome di stadio vuoto o non testuale")
            if not _is_int(s.min_caution) or s.min_caution < 0:
                p.append(f"stadio {s.name!r}: min_caution deve essere un intero >= 0")
            if not isinstance(s.reconciles, bool):
                p.append(f"stadio {s.name!r}: reconciles deve essere booleano")
        if not isinstance(self.repairs, tuple) or not all(isinstance(r, str) and r for r in self.repairs):
            return p + ["repairs: serve una tupla di stringhe non vuote"]
        if not isinstance(self.capabilities, tuple) or not all(isinstance(c, str) and c for c in self.capabilities):
            return p + ["capabilities: serve una tupla di stringhe non vuote"]
        for name in ("max_steps", "max_caution", "max_retries"):
            if not _is_int(getattr(self, name)):
                p.append(f"{name}: serve un intero")
        if not isinstance(self.budget, Budget):
            p.append("budget: serve un Budget")
        if p:
            return p

        names = [s.name for s in self.stages]
        if len(set(names)) != len(names):
            p.append("stages: nomi duplicati")
        if len(set(self.repairs)) != len(self.repairs):
            p.append("repairs: nomi duplicati")
        if set(names) & set(self.repairs):
            p.append("stages e repairs: nomi in comune")
        if len(set(self.capabilities)) != len(self.capabilities):
            p.append("capabilities: nomi duplicati")
        if self.max_steps < 1:
            p.append("max_steps: deve essere >= 1")
        if self.max_caution < 0:
            p.append("max_caution: deve essere >= 0")
        if self.max_retries < 0:
            p.append("max_retries: deve essere >= 0")
        for s in self.stages:
            if s.min_caution > self.max_caution:
                p.append(f"stadio {s.name!r}: min_caution {s.min_caution} oltre max_caution, mai raggiungibile")
        if self.stages[-1].min_caution != 0:
            p.append("lo stadio conclusivo deve avere min_caution 0 (sempre richiesto)")
        if sum(1 for s in self.stages if s.reconciles) > 1:
            p.append("al più uno stadio può avere reconciles=true")
        always = sum(1 for s in self.stages if s.min_caution == 0)
        if self.max_steps < always:
            p.append(f"max_steps {self.max_steps} insufficiente: servono almeno {always} passi")
        b = self.budget
        for name in ("tokens", "eur_micro", "reserve_tokens", "reserve_eur_micro"):
            value = getattr(b, name)
            if not _is_int(value) or value < 0:
                p.append(f"budget.{name}: serve un intero >= 0")
        if not p and (b.reserve_tokens > b.tokens or b.reserve_eur_micro > b.eur_micro):
            p.append("budget: la riserva per azione supera il tetto, nessuna azione potrebbe partire")
        c = self.min_confidence
        if isinstance(c, bool) or not isinstance(c, (int, float)) or math.isnan(c) or not 0 <= c <= 1:
            p.append("min_confidence: serve un numero tra 0 e 1")
        return p

    # -- proprietà derivate --------------------------------------------------
    @cached_property
    def reconciler(self) -> int | None:
        """Indice dello stadio che riconcilia le nuove evidenze, se esiste."""
        for j, stage in enumerate(self.stages):
            if stage.reconciles:
                return j
        return None

    # -- serializzazione -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "target": self.target,
            "mission": self.mission,
            "stages": [
                {"name": s.name, "min_caution": s.min_caution, "reconciles": s.reconciles}
                for s in self.stages
            ],
            "repairs": list(self.repairs),
            "max_steps": self.max_steps,
            "max_caution": self.max_caution,
            "max_retries": self.max_retries,
            "capabilities": list(self.capabilities),
            "budget": {
                "tokens": self.budget.tokens,
                "eur": micro_to_eur(self.budget.eur_micro),
                "reserve_tokens": self.budget.reserve_tokens,
                "reserve_eur": micro_to_eur(self.budget.reserve_eur_micro),
            },
            "min_confidence": self.min_confidence,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Genome":
        if not isinstance(data, dict):
            raise GenomeError("il genoma deve essere un oggetto JSON")
        unknown = set(data) - _KEYS
        if unknown:
            raise GenomeError(f"chiavi sconosciute nel genoma: {sorted(unknown)}")
        missing = _REQUIRED - set(data)
        if missing:
            raise GenomeError(f"chiavi mancanti nel genoma: {sorted(missing)}")
        raw_stages = data["stages"]
        if not isinstance(raw_stages, list):
            raise GenomeError("stages: serve una lista")
        stages = []
        for raw in raw_stages:
            if not isinstance(raw, dict) or "name" not in raw or set(raw) - _STAGE_KEYS:
                raise GenomeError(f"stadio non valido: {raw!r}")
            stages.append(Stage(raw["name"], raw.get("min_caution", 0), raw.get("reconciles", False)))
        raw_budget = data.get("budget", {})
        if not isinstance(raw_budget, dict) or set(raw_budget) - _BUDGET_KEYS:
            raise GenomeError(f"budget non valido: {raw_budget!r}")
        budget = Budget(
            tokens=raw_budget.get("tokens", 0),
            eur_micro=eur_to_micro(raw_budget.get("eur", 0)),
            reserve_tokens=raw_budget.get("reserve_tokens", 0),
            reserve_eur_micro=eur_to_micro(raw_budget.get("reserve_eur", 0)),
        )
        for key in ("repairs", "capabilities"):
            if not isinstance(data.get(key, []), list):
                raise GenomeError(f"{key}: serve una lista")
        return cls(
            target=data["target"],
            mission=data["mission"],
            stages=tuple(stages),
            repairs=tuple(data["repairs"]),
            max_steps=data["max_steps"],
            max_caution=data["max_caution"],
            max_retries=data["max_retries"],
            capabilities=tuple(data.get("capabilities", [])),
            budget=budget,
            min_confidence=data.get("min_confidence", 0.0),
            version=data.get("version", "0.2"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Genome":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GenomeError(f"impossibile leggere il genoma {path}: {exc}") from exc
        return cls.from_dict(data)

    def digest(self) -> str:
        """Impronta SHA-256 del genoma in forma canonica."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def default_genome() -> Genome:
    """Genoma predefinito 0.2: la pipeline della 0.1 più uno stadio distinto per prudenza 2."""
    return Genome(
        target="GPTdot (simulato)",
        mission="Preparare una proposta SIK da schede fittizie",
        stages=(
            Stage("classifica"),
            Stage("confronta", min_caution=1, reconciles=True),
            Stage("controverifica", min_caution=2),
            Stage("sintetizza"),
        ),
        repairs=("verifica_campo", "verifica_fonte"),
        max_steps=8,
        max_caution=2,
        max_retries=1,
        capabilities=("leggi_scheda",),
        budget=Budget(tokens=20_000, eur_micro=500_000, reserve_tokens=1_000, reserve_eur_micro=20_000),
        min_confidence=0.6,
    )
