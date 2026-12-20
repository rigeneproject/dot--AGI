"""DCEK-GES 0.2 - nucleo puro: la funzione di transizione.

Nessun I/O, nessun orologio, nessuna casualità: `step(genoma, stato, evento)` restituisce
sempre lo stesso stato per gli stessi argomenti. Tutto ciò che è persistente, costoso o
esterno vive nell'harness, che può cambiare lo stato solo passando da qui.

Regole in breve
- Gli stadi della pipeline si eseguono in ordine. Uno stadio è richiesto se la prudenza
  ha raggiunto la sua soglia, oppure se ci sono nuove evidenze e lo stadio le riconcilia.
- L'obiettivo principale è sempre il primo stadio richiesto e non ancora verificato.
  Se un evento rende richiesto uno stadio precedente, tutto ciò che viene dopo va rifatto.
- VERIFIED chiude l'obiettivo corrente. Chiudere una riparazione non certifica il genitore.
- GAP apre una riparazione e alza la prudenza. UNVERIFIED e FAILED lasciano l'obiettivo
  aperto e alzano la prudenza; FAILED consuma anche un ritentativo.
- NEW_EVIDENCE non chiude nulla: riapre lo stadio di riconciliazione.
- Un evento che renderebbe impossibile concludere entro i passi rimasti non viene
  accettato: il ciclo termina in BUDGET senza sprecare il passo.
- Ogni stato terminale conserva lo stato precedente come traccia e registra il motivo.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .genome import Genome


class Status:
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"      # sospeso: riprende solo con RESUME esplicito
    DONE = "DONE"          # tutti gli stadi richiesti sono stati verificati
    BUDGET = "BUDGET"      # passi o risorse insufficienti per concludere
    DEPTH = "DEPTH"        # troppe lacune annidate
    RETRIES = "RETRIES"    # troppi fallimenti verificati
    STOPPED = "STOPPED"    # arresto richiesto
    DENIED = "DENIED"      # autorizzazione negata
    REFUSED = "REFUSED"    # rifiuto esplicito
    REVIEW = "REVIEW"      # serve una valutazione umana
    REPLAN = "REPLAN"      # le premesse dell'obiettivo sono cambiate
    INVALID = "INVALID"    # evento non riconosciuto


class Event:
    # operativi: se accettati consumano un passo
    VERIFIED = "VERIFIED"
    NEW_EVIDENCE = "NEW_EVIDENCE"
    GAP = "GAP"
    UNVERIFIED = "UNVERIFIED"
    FAILED = "FAILED"
    # di arresto o sospensione: non consumano passi
    STOP = "STOP"
    PAUSE = "PAUSE"
    DENIED = "DENIED"
    REFUSED = "REFUSED"
    UNCLEAR = "UNCLEAR"
    CONFLICT = "CONFLICT"
    CONTEXT_CHANGED = "CONTEXT_CHANGED"
    EXHAUSTED = "EXHAUSTED"
    # di controllo
    RESUME = "RESUME"
    # segnaposto per tutto ciò che non è riconosciuto
    UNKNOWN = "UNKNOWN"


TERMINAL = frozenset({
    Status.DONE, Status.BUDGET, Status.DEPTH, Status.RETRIES, Status.STOPPED,
    Status.DENIED, Status.REFUSED, Status.REVIEW, Status.REPLAN, Status.INVALID,
})

OPERATIONAL = frozenset({
    Event.VERIFIED, Event.NEW_EVIDENCE, Event.GAP, Event.UNVERIFIED, Event.FAILED,
})

HALTS = {
    Event.STOP: Status.STOPPED,
    Event.PAUSE: Status.PAUSED,
    Event.DENIED: Status.DENIED,
    Event.REFUSED: Status.REFUSED,
    Event.UNCLEAR: Status.REVIEW,
    Event.CONFLICT: Status.REVIEW,
    Event.CONTEXT_CHANGED: Status.REPLAN,
    Event.EXHAUSTED: Status.BUDGET,
}


@dataclass(frozen=True)
class State:
    status: str = Status.ACTIVE
    done: frozenset = frozenset()  # indici degli stadi verificati e ancora validi
    depth: int = 0                 # riparazioni aperte
    caution: int = 0               # prudenza
    fresh: bool = False            # nuove evidenze non ancora riconciliate
    ticks: int = 0                 # passi consumati
    retries: int = 0               # fallimenti verificati
    reason: str = ""               # evento che ha causato arresto o sospensione


INITIAL = State()


def pending(g: Genome, done: frozenset, caution: int, fresh: bool) -> tuple[int, ...]:
    """Indici, in ordine, degli stadi richiesti e non ancora verificati."""
    return tuple(
        j for j, stage in enumerate(g.stages)
        if j not in done and (caution >= stage.min_caution or (fresh and stage.reconciles))
    )


def min_remaining(g: Genome, s: State) -> int:
    """Passi minimi ancora necessari per concludere, se da ora ogni esito fosse VERIFIED."""
    return s.depth + len(pending(g, s.done, s.caution, s.fresh))


def stack(g: Genome, s: State) -> tuple[str, ...]:
    """Pila degli obiettivi: obiettivo principale in fondo, corrente in cima."""
    todo = pending(g, s.done, s.caution, s.fresh)
    if not todo:
        return ()
    return (g.stages[todo[0]].name,) + g.repairs[: s.depth]


def current_goal(g: Genome, s: State) -> str | None:
    goals = stack(g, s)
    return goals[-1] if goals else None


def step(g: Genome, s: State, e: Any) -> State:
    """Applica un evento allo stato. Funzione pura e totale."""
    if s.status in TERMINAL:
        return s
    if s.status == Status.PAUSED:
        if e == Event.RESUME:
            return replace(s, status=Status.ACTIVE, reason="")
        if e == Event.STOP:
            return replace(s, status=Status.STOPPED, reason=Event.STOP)
        return s
    if not isinstance(e, str):
        return replace(s, status=Status.INVALID, reason=Event.UNKNOWN)
    if e == Event.RESUME:
        return s
    if e in HALTS:
        return replace(s, status=HALTS[e], reason=e)
    if e not in OPERATIONAL:
        return replace(s, status=Status.INVALID, reason=Event.UNKNOWN)

    done, depth, caution, fresh, retries = s.done, s.depth, s.caution, s.fresh, s.retries
    if e == Event.VERIFIED:
        if depth > 0:
            depth -= 1  # la riparazione non certifica il genitore
        else:
            j = pending(g, done, caution, fresh)[0]
            done = done | {j}
            if g.stages[j].reconciles:
                fresh = False
    elif e == Event.GAP:
        if depth >= len(g.repairs):
            return replace(s, status=Status.DEPTH, reason=e)
        depth += 1
        caution = min(g.max_caution, caution + 1)
    elif e == Event.NEW_EVIDENCE:
        if g.reconciler is None:
            return replace(s, status=Status.REVIEW, reason=e)
        fresh = True
        done = done - {g.reconciler}
    elif e == Event.UNVERIFIED:
        caution = min(g.max_caution, caution + 1)
    else:  # FAILED
        if retries >= g.max_retries:
            return replace(s, status=Status.RETRIES, reason=e)
        retries += 1
        caution = min(g.max_caution, caution + 1)

    todo = pending(g, done, caution, fresh)
    if todo:
        # uno stadio precedente tornato necessario invalida quelli successivi
        done = done & frozenset(range(todo[0]))
        todo = pending(g, done, caution, fresh)
    ticks = s.ticks + 1
    if depth + len(todo) == 0:
        return State(Status.DONE, done, depth, caution, fresh, ticks, retries, "")
    if ticks + depth + len(todo) > g.max_steps:
        return replace(s, status=Status.BUDGET, reason=e)
    return State(Status.ACTIVE, done, depth, caution, fresh, ticks, retries, "")


def state_to_dict(s: State) -> dict[str, Any]:
    return {
        "status": s.status,
        "done": sorted(s.done),
        "depth": s.depth,
        "caution": s.caution,
        "fresh": s.fresh,
        "ticks": s.ticks,
        "retries": s.retries,
        "reason": s.reason,
    }


def state_from_dict(data: dict[str, Any]) -> State:
    return State(
        status=data["status"],
        done=frozenset(data["done"]),
        depth=data["depth"],
        caution=data["caution"],
        fresh=data["fresh"],
        ticks=data["ticks"],
        retries=data["retries"],
        reason=data["reason"],
    )
