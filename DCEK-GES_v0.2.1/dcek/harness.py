"""Harness: il codice possiede stato, budget, permessi e arresto.

Il modello (o la persona) viene chiamato solo per le parti che richiedono giudizio:
eseguire un obiettivo, classificare un esito, verificarlo. Non può cambiare lo stato,
alzare un limite, concedersi uno strumento o riattivare un ciclo fermo.

Ordine di precedenza a ogni azione: kill switch, comandi dell'operatore, budget,
esito dell'azione.

Limiti dichiarati: l'arresto ha effetto ai confini delle azioni (un'azione già partita
non viene interrotta a metà) e la spesa di una singola azione è contabilizzata a
posteriori, quindi il tetto può essere superato al massimo del costo di un'azione.

Un'azione non ripetibile non viene mai eseguita due volte senza che lo decida una persona:
né se è stata interrotta, né se il suo esito è arrivato a ciclo sospeso. Una pausa e una
ripresa nel frattempo non cambiano nulla.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import __version__
from .contracts import (
    ActionContext, Actor, BudgetExceeded, Classifier, Cost, PermissionDenied, ToolGate, Validator,
    as_text, declared_cost,
)
from .gating import Channel, admit, resolve
from .genome import Genome, GenomeError
from .kernel import (
    INITIAL, Event, State, Status, current_goal, stack, state_from_dict, state_to_dict, step,
)
from .store import ConcurrencyError, DuplicateError, Kind, Record, Store

# Tentativi di scrittura quando un altro scrittore si intromette. È una taratura:
# i test fissano che si riprovi e che alla fine ci si arrenda, non il numero esatto.
_ATTEMPTS = 5  # pragma: no mutate


class HarnessError(Exception):
    """Il ciclo non può essere aperto o il comando non è ammesso."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _plain(value: Any, kinds: tuple[type, ...]) -> Any:
    """Valore così com'è se è del tipo atteso, altrimenti la sua descrizione testuale.

    Un adattatore può restituire qualunque cosa: il registro deve poterla scrivere comunque.
    """
    return value if isinstance(value, kinds) and not isinstance(value, bool) else repr(value)


def stored_genome(records: list[Record]) -> Genome:
    """Il genoma registrato all'apertura del ciclo."""
    if not records or records[0].kind != Kind.START:
        raise HarnessError("il registro non inizia con l'apertura di un ciclo")
    try:
        return Genome.from_dict(records[0].payload["genome"])
    except (KeyError, GenomeError) as exc:
        raise HarnessError(f"genoma registrato non valido: {exc}") from exc


def spent(records: list[Record]) -> Cost:
    """Spesa totale, ricavata dagli esiti registrati."""
    total = Cost()
    for r in records:
        if r.kind == Kind.OUTCOME:
            cost = r.payload["cost"]
            total += Cost(cost["tokens"], cost["eur_micro"])
    return total


def applied(records: Sequence[Record], index: int) -> bool:
    """Vero se l'esito in quella posizione è entrato nello stato del ciclo.

    Un esito che arriva a ciclo sospeso o fermo resta scritto nel registro, ma il nucleo lo
    ignora: non è una verifica acquisita, qualunque evento porti.
    """
    return records[index - 1].state["status"] == Status.ACTIVE


def unsettled(records: Sequence[Record]) -> tuple[Record, bool] | None:
    """L'ultima azione, se il suo esito non è entrato nello stato.

    Restituisce la riga e se l'esito è almeno noto: False se l'azione è stata interrotta,
    True se è finita a ciclo sospeso. I comandi arrivati dopo non contano: non dicono nulla
    su ciò che l'azione ha fatto.
    """
    for index in reversed(range(len(records))):
        record = records[index]
        if record.kind == Kind.INTENT:
            return record, False
        if record.kind == Kind.OUTCOME:
            return None if applied(records, index) else (record, True)
    # equivalente al ritorno implicito
    return None  # pragma: no mutate


def audit(store: Store) -> list[str]:
    """Ricontrolla il registro: catena di hash, ricalcolo di ogni stato, un'azione alla volta."""
    problems = list(store.verify_chain())
    records = store.records()
    if not records:
        return problems + ["registro vuoto"]
    try:
        g = stored_genome(records)
    except HarnessError as exc:
        return problems + [str(exc)]
    if g.digest() != records[0].payload.get("digest"):
        problems.append("riga 1: l'impronta del genoma non corrisponde al genoma registrato")
    state = INITIAL
    if records[0].state != state_to_dict(state):
        problems.append("riga 1: lo stato iniziale registrato non è quello previsto")
    waiting = None  # intento ancora senza esito
    for r in records[1:]:
        if r.kind == Kind.START:
            problems.append(f"riga {r.seq}: seconda apertura nello stesso registro")
        if r.kind == Kind.INTENT:
            if waiting is not None:
                problems.append(f"riga {r.seq}: nuova azione mentre quella della riga {waiting} non ha un esito")
            waiting = r.seq
        if r.kind == Kind.OUTCOME:
            waiting = None
        if r.event is not None:
            state = step(g, state, r.event)
        if r.state != state_to_dict(state):
            problems.append(f"riga {r.seq}: lo stato registrato differisce dal ricalcolo")
            break
    return problems


class Cycle:
    """Un ciclo già aperto: lettura dello stato, controllo, comandi dell'operatore."""

    def __init__(self, store: Store, *, clock: Callable[[], str] | None = None) -> None:
        self.store = store
        self._clock = clock or _now
        self.genome = stored_genome(store.records())

    @property
    def state(self) -> State:
        return state_from_dict(self.store.records()[-1].state)

    def audit(self) -> list[str]:
        return audit(self.store)

    def spent(self) -> Cost:
        return spent(self.store.records())

    def operator(self, command: str) -> State:
        """STOP, PAUSE o RESUME da parte della persona responsabile."""
        if command not in (Event.STOP, Event.PAUSE, Event.RESUME):
            raise HarnessError(f"comando non ammesso: {command!r}")
        state = self.state
        if command == Event.RESUME and state.status != Status.PAUSED:
            raise HarnessError(f"RESUME è ammesso solo da PAUSED (stato attuale: {state.status})")
        return self._control(Channel.OPERATOR, command, {"note": "comando dell'operatore"})

    def _control(self, channel: str, event: str, payload: dict[str, Any]) -> State:
        admitted = admit(channel, event)
        for _ in range(_ATTEMPTS):
            last = self.store.records()[-1]
            state = state_from_dict(last.state)
            new = step(self.genome, state, admitted)
            if new == state:
                return state  # un comando senza effetto non lascia righe nel registro
            try:
                self.store.append(expected_seq=last.seq, ts=self._clock(), kind=Kind.CONTROL,
                                  channel=channel, event=admitted, idem_key=None,
                                  payload=payload, state=state_to_dict(new))
                # senza questo ritorno il giro successivo trova il comando già applicato
                # (ogni comando ripetuto è senza effetto) e restituisce lo stesso stato
                return new  # pragma: no mutate
            except ConcurrencyError:
                continue
        raise ConcurrencyError("troppi conflitti di scrittura sul registro")


class Harness(Cycle):
    """Apre o riprende un ciclo e lo fa avanzare un'azione alla volta."""

    def __init__(self, store: Store, actor: Actor, classifier: Classifier, validator: Validator, *,
                 genome: Genome | None = None, tools: Mapping[str, Callable[..., Any]] | None = None,
                 kill_switch: str | Path | None = None, clock: Callable[[], str] | None = None,
                 inputs: Mapping[str, Any] | None = None) -> None:
        """`inputs` descrive ciò su cui il ciclo lavora (per esempio le impronte delle schede).

        Viene scritto all'apertura, prima di ogni azione, e deve essere identico a ogni
        ripresa: un ciclo non può concludersi su fonti diverse da quelle con cui è iniziato.
        """
        self.store = store
        fixed = json.loads(as_text(inputs))  # come si rileggerà dal registro; None resta None
        self._clock = clock or _now
        self.actor, self.classifier, self.validator = actor, classifier, validator
        self.tools = dict(tools or {})
        self.kill_switch = Path(kill_switch) if kill_switch is not None else None
        records = store.records()
        if not records:
            if genome is None:
                raise HarnessError("registro vuoto: per aprire un ciclo serve un genoma")
            self.genome = genome
            self._check_tools()
            payload = {"genome": genome.to_dict(), "digest": genome.digest(), "dcek": __version__}
            if fixed is not None:
                payload["inputs"] = fixed
            store.append(expected_seq=0, ts=self._clock(), kind=Kind.START, channel=Channel.HARNESS,
                         event=None, idem_key="start", payload=payload, state=state_to_dict(INITIAL))
            return
        self.genome = stored_genome(records)
        if genome is not None and genome.digest() != self.genome.digest():
            raise HarnessError("il genoma fornito è diverso da quello con cui il ciclo è stato aperto")
        recorded = records[0].payload.get("inputs")
        if recorded != fixed:
            raise HarnessError(
                "il ciclo è stato aperto senza fissare fonti e requisiti, per esempio da una versione "
                "precedente: per usarli apri un nuovo ciclo" if recorded is None else
                "fonti o requisiti diversi da quelli fissati all'apertura del ciclo: "
                "riprendi con gli stessi, oppure apri un nuovo ciclo")
        self._check_tools()
        problems = audit(store)
        if problems:
            raise HarnessError("registro non integro, il ciclo non viene ripreso: " + "; ".join(problems))

    def _check_tools(self) -> None:
        missing = [c for c in self.genome.capabilities if c not in self.tools]
        if missing:
            raise HarnessError(f"capacità dichiarate nel genoma ma senza strumento registrato: {missing}")

    # -- controlli prima e dopo l'azione -------------------------------------------
    def _killed(self) -> bool:
        return self.kill_switch is not None and self.kill_switch.exists()

    def _exhausted(self, records: list[Record]) -> str | None:
        used, b = spent(records), self.genome.budget
        if used.tokens > b.tokens or b.tokens - used.tokens < b.reserve_tokens:
            return f"token: spesi {used.tokens} su {b.tokens}, riserva richiesta {b.reserve_tokens}"
        if used.eur_micro > b.eur_micro or b.eur_micro - used.eur_micro < b.reserve_eur_micro:
            return f"euro: spesi {used.eur_micro} su {b.eur_micro} micro-euro, riserva richiesta {b.reserve_eur_micro}"
        # equivalente al ritorno implicito
        return None  # pragma: no mutate

    def _idempotent(self, goal: str) -> bool:
        probe = getattr(self.actor, "idempotent", None)
        return bool(probe(goal)) if callable(probe) else False

    # -- una azione -----------------------------------------------------------------
    def tick(self) -> State:
        """Esegue al più un'azione e restituisce lo stato risultante."""
        for _ in range(_ATTEMPTS):
            try:
                prepared = self._prepare()
                break
            except ConcurrencyError:
                continue
        else:
            raise ConcurrencyError("troppi conflitti di scrittura sul registro")
        if isinstance(prepared, State):
            return prepared
        base_seq, attempt, goal, state, records = prepared
        channel, event, payload = self._act(goal, state, attempt, records)
        if self._killed():
            payload["superseded"] = {"channel": channel, "event": _plain(event, (str,))}
            payload["note"] = "kill switch durante l'azione: l'esito non viene applicato"
            channel, event = Channel.HARNESS, Event.STOP
        return self._outcome(base_seq, attempt, channel, event, payload)

    def _prepare(self) -> State | tuple[int, int, str, State, list[Record]]:
        records = self.store.records()
        last = records[-1]
        state = state_from_dict(last.state)
        if state.status != Status.ACTIVE:
            return state
        if self._killed():
            return self._control(Channel.HARNESS, Event.STOP, {"note": "kill switch"})
        why = self._exhausted(records)
        if why:
            return self._control(Channel.HARNESS, Event.EXHAUSTED, {"note": why})
        goal = current_goal(self.genome, state)
        left = unsettled(records)
        if left:
            action, known = left
            attempt = action.payload["attempt"]
            if not self._idempotent(goal):
                why = "conclusa a ciclo sospeso, con un esito non applicato" if known else "interrotta senza esito registrato"
                return self._control(Channel.HARNESS, Event.UNCLEAR, {
                    "attempt": attempt, "goal": goal,
                    "note": f"azione {why}: non viene ripetuta alla cieca",
                })
            if not known:
                return last.seq, attempt, goal, state, records  # stesso intento, ripreso
        attempt = sum(1 for r in records if r.kind == Kind.INTENT) + 1
        record = self.store.append(
            expected_seq=last.seq, ts=self._clock(), kind=Kind.INTENT, channel=Channel.HARNESS,
            event=None, idem_key=f"intent:{attempt}",
            payload={"attempt": attempt, "goal": goal, "stack": list(stack(self.genome, state))},
            state=last.state,
        )
        return record.seq, attempt, goal, state, records

    def _act(self, goal: str, state: State, attempt: int, records: list[Record]) -> tuple[str, Any, dict[str, Any]]:
        g = self.genome
        used = spent(records)
        gate = ToolGate(g.capabilities, self.tools)
        ctx = ActionContext(
            mission=g.mission, stack=stack(g, state), caution=state.caution, attempt=attempt,
            # mai negativi: un'azione parte solo dopo il controllo del budget
            remaining_tokens=g.budget.tokens - used.tokens,
            remaining_eur_micro=g.budget.eur_micro - used.eur_micro, gate=gate,
        )
        payload: dict[str, Any] = {"attempt": attempt, "goal": goal, "caution": state.caution}
        cost = Cost()

        def finish(channel: str, event: Any) -> tuple[str, Any, dict[str, Any]]:
            payload["cost"] = {"tokens": cost.tokens, "eur_micro": cost.eur_micro}
            payload["tools"] = list(gate.calls)
            payload["tool_log"] = list(gate.log)
            return channel, event, payload

        # Un'azione può costare anche se fallisce: la spesa dichiarata si conta sempre.
        try:
            observation = self.actor.act(goal, ctx)
            cost += observation.cost
            payload["observation"] = _plain(observation.text, (str,))
        except PermissionDenied as exc:
            cost += declared_cost(exc)
            payload["denied_tool"] = exc.tool
            return finish(Channel.HARNESS, Event.DENIED)
        except BudgetExceeded as exc:
            cost += declared_cost(exc)
            payload["note"] = f"budget esaurito durante l'azione: {exc}"
            return finish(Channel.HARNESS, Event.EXHAUSTED)
        except Exception as exc:  # noqa: BLE001 - qualunque errore dell'adattatore va a revisione
            cost += declared_cost(exc)
            payload["error"] = f"esecuzione: {type(exc).__name__}: {exc}"
            return finish(Channel.HARNESS, Event.UNCLEAR)
        try:
            classification = self.classifier.classify(goal, observation)
            cost += classification.cost
            payload["classification"] = {
                "event": _plain(classification.event, (str,)),
                "confidence": _plain(classification.confidence, (int, float)),
                "rationale": _plain(classification.rationale, (str,)),
            }
            validation = None
            if classification.event == Event.VERIFIED:  # il validatore serve solo per i successi dichiarati
                validation = self.validator.validate(goal, observation)
                cost += validation.cost
                payload["validation"] = {
                    "verdict": _plain(validation.verdict, (str,)),
                    "evidence": [_plain(item, (str,)) for item in validation.evidence],
                    "gaps": [_plain(item, (str,)) for item in validation.gaps],
                }
            event = resolve(g, classification, validation)
        except Exception as exc:  # noqa: BLE001
            cost += declared_cost(exc)
            payload["error"] = f"valutazione: {type(exc).__name__}: {exc}"
            return finish(Channel.HARNESS, Event.UNCLEAR)
        return finish(Channel.ENV, event)

    def _outcome(self, base_seq: int, attempt: int, channel: str, event: Any, payload: dict[str, Any]) -> State:
        admitted = admit(channel, event)
        payload["resolved"] = admitted
        key = f"outcome:{attempt}"
        for _ in range(_ATTEMPTS):
            records = self.store.records()
            last = records[-1]
            if any(r.idem_key == key for r in records):
                return state_from_dict(last.state)  # esito già registrato: non si applica due volte
            if last.seq != base_seq:
                newer = [r for r in records if r.seq > base_seq]
                if any(r.kind != Kind.CONTROL for r in newer):
                    raise ConcurrencyError("un altro processo sta eseguendo azioni su questo ciclo")
                payload["late"] = True  # un comando è arrivato durante l'azione: decide il nucleo
            state = state_from_dict(last.state)
            new = step(self.genome, state, admitted)
            try:
                self.store.append(expected_seq=last.seq, ts=self._clock(), kind=Kind.OUTCOME,
                                  channel=channel, event=admitted, idem_key=key,
                                  payload=payload, state=state_to_dict(new))
                # senza questo ritorno il giro successivo ritrova l'esito e restituisce lo stesso stato
                return new  # pragma: no mutate
            except (DuplicateError, ConcurrencyError):
                continue  # si rilegge il registro e si decide di nuovo
        raise ConcurrencyError("troppi conflitti di scrittura sul registro")

    def run(self, max_actions: int | None = None) -> State:
        """Avanza finché il ciclo resta attivo, o per al più `max_actions` azioni."""
        done = 0
        while True:
            if max_actions is not None and done >= max_actions:
                return self.state
            state = self.tick()
            done += 1
            if state.status != Status.ACTIVE:
                return state
