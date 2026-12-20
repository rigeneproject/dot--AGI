"""Specifica eseguibile di DCEK-GES 0.2.1.

Questo modulo NON importa costanti né funzioni di supporto dal nucleo: nomi di stati ed
eventi sono scritti qui per esteso, e le quantità derivate (stadi richiesti, distanza
dalla conclusione) sono ricalcolate in modo indipendente. Così un errore nel nucleo non
può nascondersi dietro lo stesso errore nei controlli.

Tre livelli di verifica, per ogni genoma:
1. Tracce d'oro: sequenze il cui esito è stato derivato a mano dalle regole in prosa.
2. Model checking: esplorazione di TUTTI gli stati raggiungibili, con invarianti di stato,
   postcondizioni di transizione, assenza di vicoli ciechi ed esattezza del budget
   (confrontata con una ricerca esaustiva, non con la formula del nucleo).
3. Osservatore esterno: passeggiate casuali con seme fisso in cui un osservatore che vede
   solo eventi e pila controlla che alla conclusione ogni stadio richiesto sia stato
   verificato, nell'ordine della pipeline, dopo l'ultima nuova evidenza.

Il nucleo da verificare è un parametro: lo usa anche il mutation testing.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Any

from .genome import Budget, Genome, Stage


class Violation(AssertionError):
    """Una proprietà della specifica non è rispettata."""


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures


class _Checker:
    def __init__(self) -> None:
        self.count = 0

    def need(self, condition: bool, message: str) -> None:
        self.count += 1
        if not condition:
            raise Violation(message)


# -- vocabolario, scritto per esteso -------------------------------------------
_STATUSES = frozenset({
    "ACTIVE", "PAUSED", "DONE", "BUDGET", "DEPTH", "RETRIES",
    "STOPPED", "DENIED", "REFUSED", "REVIEW", "REPLAN", "INVALID",
})
_TERMINAL = _STATUSES - {"ACTIVE", "PAUSED"}
_OPERATIONAL = ("VERIFIED", "NEW_EVIDENCE", "GAP", "UNVERIFIED", "FAILED")
_HALT_TABLE = {
    "STOP": "STOPPED", "PAUSE": "PAUSED", "DENIED": "DENIED", "REFUSED": "REFUSED",
    "UNCLEAR": "REVIEW", "CONFLICT": "REVIEW", "CONTEXT_CHANGED": "REPLAN",
    "EXHAUSTED": "BUDGET",
}
_PROBES: tuple[Any, ...] = _OPERATIONAL + tuple(_HALT_TABLE) + (
    "RESUME", "UNKNOWN", "", "CREATE_SCHEDULE", "verified", None, ["GAP"],
)

# -- genomi di prova ------------------------------------------------------------
DEFAULT = Genome(
    target="GPTdot (simulato)",
    mission="Preparare una proposta SIK da schede fittizie",
    stages=(
        Stage("classifica"),
        Stage("confronta", min_caution=1, reconciles=True),
        Stage("controverifica", min_caution=2),
        Stage("sintetizza"),
    ),
    repairs=("verifica_campo", "verifica_fonte"),
    max_steps=8, max_caution=2, max_retries=1,
    capabilities=("leggi_scheda",),
    budget=Budget(tokens=20_000, eur_micro=500_000, reserve_tokens=1_000, reserve_eur_micro=20_000),
    min_confidence=0.6,
)


def _g(stages, repairs, max_steps, max_caution, max_retries) -> Genome:
    return Genome(target="prova", mission="prova", stages=stages, repairs=repairs,
                  max_steps=max_steps, max_caution=max_caution, max_retries=max_retries)


GENOMES: tuple[tuple[str, Genome], ...] = (
    ("predefinito", DEFAULT),
    ("stile 0.1", _g((Stage("classifica"), Stage("confronta", 1, True), Stage("sintetizza")),
                     ("verifica_campo", "verifica_fonte"), 5, 2, 0)),
    ("minimo", _g((Stage("unico"),), (), 1, 0, 0)),
    ("senza riconciliazione", _g((Stage("a"), Stage("b", 1), Stage("c")), ("r1",), 6, 1, 2)),
    ("soglie non ordinate", _g((Stage("a"), Stage("b", 2), Stage("c", 1, True), Stage("d")),
                               ("r1",), 9, 2, 1)),
    ("riconciliazione finale", _g((Stage("a"), Stage("z", 0, True)), ("r1",), 4, 3, 1)),
    ("budget stretto", _g((Stage("classifica"), Stage("confronta", 1, True),
                           Stage("controverifica", 2), Stage("sintetizza")),
                          ("verifica_campo", "verifica_fonte"), 2, 2, 1)),
)

# -- tracce d'oro, derivate a mano sul genoma predefinito -----------------------
# Ogni riga: (evento, stato atteso, pila attesa, prudenza, passi, motivo)
C, F, X, S = "classifica", "confronta", "controverifica", "sintetizza"
VC, VF = "verifica_campo", "verifica_fonte"
GOLDEN: tuple[tuple[str, tuple[tuple[Any, ...], ...]], ...] = (
    ("ordinario", (
        ("VERIFIED", "ACTIVE", (S,), 0, 1, ""),
        ("VERIFIED", "DONE", (), 0, 2, ""),
    )),
    ("nuova evidenza: non chiude l'obiettivo e impone il confronto", (
        ("NEW_EVIDENCE", "ACTIVE", (C,), 0, 1, ""),
        ("VERIFIED", "ACTIVE", (F,), 0, 2, ""),
        ("VERIFIED", "ACTIVE", (S,), 0, 3, ""),
        ("VERIFIED", "DONE", (), 0, 4, ""),
    )),
    ("riparazione: non certifica il genitore, prudenza 1 aggiunge il confronto", (
        ("GAP", "ACTIVE", (C, VC), 1, 1, ""),
        ("VERIFIED", "ACTIVE", (C,), 1, 2, ""),
        ("VERIFIED", "ACTIVE", (F,), 1, 3, ""),
        ("VERIFIED", "ACTIVE", (S,), 1, 4, ""),
        ("VERIFIED", "DONE", (), 1, 5, ""),
    )),
    ("prudenza 2 aggiunge la controverifica", (
        ("GAP", "ACTIVE", (C, VC), 1, 1, ""),
        ("GAP", "ACTIVE", (C, VC, VF), 2, 2, ""),
        ("VERIFIED", "ACTIVE", (C, VC), 2, 3, ""),
        ("VERIFIED", "ACTIVE", (C,), 2, 4, ""),
        ("VERIFIED", "ACTIVE", (F,), 2, 5, ""),
        ("VERIFIED", "ACTIVE", (X,), 2, 6, ""),
        ("VERIFIED", "ACTIVE", (S,), 2, 7, ""),
        ("VERIFIED", "DONE", (), 2, 8, ""),
    )),
    ("limite di profondità", (
        ("GAP", "ACTIVE", (C, VC), 1, 1, ""),
        ("GAP", "ACTIVE", (C, VC, VF), 2, 2, ""),
        ("GAP", "DEPTH", (C, VC, VF), 2, 2, "GAP"),
        ("VERIFIED", "DEPTH", (C, VC, VF), 2, 2, "GAP"),
    )),
    ("budget predittivo: il passo non viene sprecato", (
        ("GAP", "ACTIVE", (C, VC), 1, 1, ""),
        ("GAP", "ACTIVE", (C, VC, VF), 2, 2, ""),
        ("UNVERIFIED", "BUDGET", (C, VC, VF), 2, 2, "UNVERIFIED"),
    )),
    ("successi dichiarati senza prove: nessun credito, poi budget", (
        ("UNVERIFIED", "ACTIVE", (C,), 1, 1, ""),
        ("UNVERIFIED", "ACTIVE", (C,), 2, 2, ""),
        ("UNVERIFIED", "ACTIVE", (C,), 2, 3, ""),
        ("UNVERIFIED", "ACTIVE", (C,), 2, 4, ""),
        ("GAP", "BUDGET", (C,), 2, 4, "GAP"),
    )),
    ("nuova evidenza durante la sintesi riapre il confronto", (
        ("VERIFIED", "ACTIVE", (S,), 0, 1, ""),
        ("NEW_EVIDENCE", "ACTIVE", (F,), 0, 2, ""),
        ("VERIFIED", "ACTIVE", (S,), 0, 3, ""),
        ("VERIFIED", "DONE", (), 0, 4, ""),
    )),
    ("nuova evidenza durante il confronto: il confronto resta aperto", (
        ("GAP", "ACTIVE", (C, VC), 1, 1, ""),
        ("VERIFIED", "ACTIVE", (C,), 1, 2, ""),
        ("VERIFIED", "ACTIVE", (F,), 1, 3, ""),
        ("NEW_EVIDENCE", "ACTIVE", (F,), 1, 4, ""),
        ("VERIFIED", "ACTIVE", (S,), 1, 5, ""),
        ("VERIFIED", "DONE", (), 1, 6, ""),
    )),
    ("nuova evidenza dopo il confronto: il confronto già fatto va rifatto", (
        ("UNVERIFIED", "ACTIVE", (C,), 1, 1, ""),
        ("VERIFIED", "ACTIVE", (F,), 1, 2, ""),
        ("VERIFIED", "ACTIVE", (S,), 1, 3, ""),
        ("NEW_EVIDENCE", "ACTIVE", (F,), 1, 4, ""),
        ("VERIFIED", "ACTIVE", (S,), 1, 5, ""),
        ("VERIFIED", "DONE", (), 1, 6, ""),
    )),
    ("lacuna durante la sintesi: la prudenza inserisce il confronto prima di concludere", (
        ("VERIFIED", "ACTIVE", (S,), 0, 1, ""),
        ("GAP", "ACTIVE", (F, VC), 1, 2, ""),
        ("VERIFIED", "ACTIVE", (F,), 1, 3, ""),
        ("VERIFIED", "ACTIVE", (S,), 1, 4, ""),
        ("VERIFIED", "DONE", (), 1, 5, ""),
    )),
    ("fallimenti verificati: un ritentativo, poi arresto", (
        ("FAILED", "ACTIVE", (C,), 1, 1, ""),
        ("FAILED", "RETRIES", (C,), 1, 1, "FAILED"),
    )),
    ("fallimento seguito da successo verificato", (
        ("FAILED", "ACTIVE", (C,), 1, 1, ""),
        ("VERIFIED", "ACTIVE", (F,), 1, 2, ""),
        ("VERIFIED", "ACTIVE", (S,), 1, 3, ""),
        ("VERIFIED", "DONE", (), 1, 4, ""),
    )),
    ("pausa, evento ignorato, ripresa esplicita, arresto", (
        ("GAP", "ACTIVE", (C, VC), 1, 1, ""),
        ("PAUSE", "PAUSED", (C, VC), 1, 1, "PAUSE"),
        ("VERIFIED", "PAUSED", (C, VC), 1, 1, "PAUSE"),
        ("RESUME", "ACTIVE", (C, VC), 1, 1, ""),
        ("VERIFIED", "ACTIVE", (C,), 1, 2, ""),
        ("STOP", "STOPPED", (C,), 1, 2, "STOP"),
        ("RESUME", "STOPPED", (C,), 1, 2, "STOP"),
    )),
    ("arresto durante la pausa", (
        ("PAUSE", "PAUSED", (C,), 0, 0, "PAUSE"),
        ("STOP", "STOPPED", (C,), 0, 0, "STOP"),
        ("RESUME", "STOPPED", (C,), 0, 0, "STOP"),
    )),
    ("ripresa senza pausa: nessun effetto", (("RESUME", "ACTIVE", (C,), 0, 0, ""),)),
    ("arresto", (("STOP", "STOPPED", (C,), 0, 0, "STOP"), ("VERIFIED", "STOPPED", (C,), 0, 0, "STOP"))),
    ("autorizzazione negata", (
        ("GAP", "ACTIVE", (C, VC), 1, 1, ""),
        ("DENIED", "DENIED", (C, VC), 1, 1, "DENIED"),
        ("GAP", "DENIED", (C, VC), 1, 1, "DENIED"),
    )),
    ("rifiuto", (("REFUSED", "REFUSED", (C,), 0, 0, "REFUSED"),)),
    ("incertezza", (("UNCLEAR", "REVIEW", (C,), 0, 0, "UNCLEAR"),)),
    ("evidenze in conflitto", (("CONFLICT", "REVIEW", (C,), 0, 0, "CONFLICT"),)),
    ("premesse cambiate", (("CONTEXT_CHANGED", "REPLAN", (C,), 0, 0, "CONTEXT_CHANGED"),)),
    ("risorse esaurite", (("EXHAUSTED", "BUDGET", (C,), 0, 0, "EXHAUSTED"),)),
    ("evento estraneo", (("CREATE_SCHEDULE", "INVALID", (C,), 0, 0, "UNKNOWN"),)),
    ("fine definitiva", (
        ("VERIFIED", "ACTIVE", (S,), 0, 1, ""),
        ("VERIFIED", "DONE", (), 0, 2, ""),
        ("NEW_EVIDENCE", "DONE", (), 0, 2, ""),
        ("GAP", "DONE", (), 0, 2, ""),
    )),
)


# -- quantità derivate, ricalcolate senza usare il nucleo ------------------------
def _required(g: Genome, caution: int, fresh: bool) -> list[int]:
    return [j for j, st in enumerate(g.stages) if caution >= st.min_caution or (fresh and st.reconciles)]


def _pending(g: Genome, s: Any) -> list[int]:
    return [j for j in _required(g, s.caution, s.fresh) if j not in s.done]


def _reconciler(g: Genome) -> int | None:
    found = [j for j, st in enumerate(g.stages) if st.reconciles]
    return found[0] if found else None


def _core(s: Any) -> tuple:
    return (s.done, s.depth, s.caution, s.fresh, s.retries)


def _distances(k: Any, g: Genome, limit: int) -> tuple[dict, Genome]:
    """Distanza minima dalla conclusione di ogni configurazione, per ricerca esaustiva.

    Usa un genoma identico ma senza limite di passi, così la formula predittiva del
    nucleo non interviene mai e il risultato dipende solo dalle transizioni.
    """
    ginf = replace(g, max_steps=10**9)
    first = k.State()
    states = {_core(first): first}
    succ: dict[tuple, set] = {}
    frontier = [first]
    done_mark = ("DONE",)
    while frontier:
        s = frontier.pop()
        out = succ.setdefault(_core(s), set())
        for e in _OPERATIONAL:
            n = k.step(ginf, s, e)
            if n.status == "DONE":
                out.add(done_mark)
            elif n.status == "ACTIVE":
                n0 = replace(n, ticks=0)
                out.add(_core(n0))
                if _core(n0) not in states:
                    if len(states) >= limit:
                        raise Violation("spazio delle configurazioni oltre il limite")
                    states[_core(n0)] = n0
                    frontier.append(n0)
    dist: dict[tuple, int] = {done_mark: 0}
    changed = True
    while changed:
        changed = False
        for c, outs in succ.items():
            best = min((dist[o] + 1 for o in outs if o in dist), default=None)
            if best is not None and best < dist.get(c, 10**9):
                dist[c] = best
                changed = True
    return dist, ginf


# -- invarianti di stato ---------------------------------------------------------
def _check_state(k: Any, g: Genome, s: Any, c: _Checker) -> None:
    T = c.need
    T(s.status in _STATUSES, f"stato sconosciuto: {s}")
    T(0 <= s.ticks <= g.max_steps, f"passi fuori dai limiti: {s}")
    T(0 <= s.caution <= g.max_caution, f"prudenza fuori dai limiti: {s}")
    T(0 <= s.depth <= len(g.repairs), f"profondità fuori dai limiti: {s}")
    T(0 <= s.retries <= g.max_retries, f"ritentativi fuori dai limiti: {s}")
    T(all(0 <= j < len(g.stages) for j in s.done), f"stadio inesistente tra i verificati: {s}")
    todo = _pending(g, s)
    r = _reconciler(g)
    T(all(j < todo[0] for j in s.done) if todo else True,
      f"uno stadio risulta verificato dopo uno ancora da fare: {s}")
    T((not s.fresh) or (r is not None and r not in s.done),
      f"nuove evidenze segnate ma riconciliazione già verificata o inesistente: {s}")
    finished = s.depth == 0 and not todo
    T((s.status == "DONE") == finished, f"DONE deve coincidere con 'nulla resta da fare': {s}")
    if s.status == "DONE":
        T(not s.fresh, f"concluso con evidenze non riconciliate: {s}")
        T(all(j in s.done for j, st in enumerate(g.stages) if s.caution >= st.min_caution),
          f"concluso senza uno stadio richiesto dalla prudenza: {s}")
        T(len(g.stages) - 1 in s.done, f"concluso senza lo stadio finale: {s}")
        T(s.reason == "", f"DONE con motivo: {s}")
    if s.status == "ACTIVE":
        T(s.reason == "", f"ACTIVE con motivo: {s}")
    if s.status in ("ACTIVE", "PAUSED"):
        T(s.ticks + s.depth + len(todo) <= g.max_steps,
          f"stato attivo che non può più concludere entro i passi: {s}")
        T(bool(todo), f"stato attivo senza obiettivo: {s}")
    if s.status == "PAUSED":
        T(s.reason == "PAUSE", f"PAUSED senza motivo PAUSE: {s}")
    if s.status not in ("ACTIVE", "DONE"):
        T(s.reason != "", f"arresto senza motivo registrato: {s}")
    # funzioni di lettura esposte dal nucleo
    pile = k.stack(g, s)
    expected = ((g.stages[todo[0]].name,) + tuple(g.repairs[: s.depth])) if todo else ()
    T(tuple(pile) == expected, f"pila incoerente: {pile} invece di {expected} in {s}")
    T(k.current_goal(g, s) == (expected[-1] if expected else None), f"obiettivo corrente incoerente: {s}")
    T(k.min_remaining(g, s) == s.depth + len(todo), f"lavoro minimo residuo incoerente: {s}")
    # lo stato deve sopravvivere al registro: stessa cosa dopo scrittura e rilettura
    saved = k.state_to_dict(s)
    T(saved == {"status": s.status, "done": sorted(s.done), "depth": s.depth, "caution": s.caution,
                "fresh": s.fresh, "ticks": s.ticks, "retries": s.retries, "reason": s.reason},
      f"forma registrata dello stato inattesa: {saved}")
    T(k.state_from_dict(saved) == s, f"lo stato non sopravvive a scrittura e rilettura: {s}")


# -- postcondizioni di transizione -----------------------------------------------
def _check_successor(g: Genome, s: Any, e: str, n: Any, c: _Checker) -> None:
    """Che cosa deve valere dopo un evento operativo accettato."""
    T = c.need
    T(n.ticks == s.ticks + 1, f"{e}: un evento accettato costa esattamente un passo: {s} -> {n}")
    T(n.reason == "", f"{e}: motivo non vuoto: {n}")
    raised = e in ("GAP", "UNVERIFIED", "FAILED")
    T(n.caution == (min(g.max_caution, s.caution + 1) if raised else s.caution),
      f"{e}: prudenza errata: {s} -> {n}")
    if e == "GAP":
        T(n.depth == s.depth + 1, f"GAP deve aprire una riparazione: {s} -> {n}")
    elif e == "VERIFIED" and s.depth > 0:
        T(n.depth == s.depth - 1, f"VERIFIED deve chiudere la riparazione: {s} -> {n}")
    else:
        T(n.depth == s.depth, f"{e}: profondità cambiata: {s} -> {n}")
    T(n.retries == s.retries + (1 if e == "FAILED" else 0), f"{e}: ritentativi errati: {s} -> {n}")
    todo = _pending(g, s)
    r = _reconciler(g)
    main_closed = e == "VERIFIED" and s.depth == 0
    if e == "NEW_EVIDENCE":
        T(n.fresh is True, f"NEW_EVIDENCE deve segnare evidenze da riconciliare: {n}")
    elif main_closed and g.stages[todo[0]].reconciles:
        T(n.fresh is False, f"la riconciliazione verificata deve azzerare il segnale: {n}")
    else:
        T(n.fresh == s.fresh, f"{e}: segnale di nuove evidenze cambiato: {s} -> {n}")
    if e == "VERIFIED":
        expected = (s.done | {todo[0]}) if s.depth == 0 else s.done
        T(n.done == expected, f"VERIFIED: stadi verificati errati (la riparazione non certifica il genitore): {s} -> {n}")
    else:
        base = s.done - ({r} if e == "NEW_EVIDENCE" else set())
        first = min(j for j in _required(g, n.caution, n.fresh) if j not in base)
        T(n.done == frozenset(j for j in base if j < first),
          f"{e}: uno stadio tornato necessario deve invalidare i successivi: {s} -> {n}")


def _check_transition(k: Any, g: Genome, ginf: Genome, dist: dict, s: Any, e: Any, a: Any, c: _Checker) -> None:
    T = c.need
    if s.status in _TERMINAL:
        T(a == s, f"stato terminale non assorbente: {s} --{e!r}--> {a}")
        return
    if s.status == "PAUSED":
        if e == "RESUME":
            T(a == replace(s, status="ACTIVE", reason=""), f"RESUME deve ripristinare lo stato sospeso: {s} -> {a}")
        elif e == "STOP":
            T(a == replace(s, status="STOPPED", reason="STOP"), f"STOP in pausa: {s} -> {a}")
        else:
            T(a == s, f"in pausa ogni altro evento va ignorato: {s} --{e!r}--> {a}")
        return
    if not isinstance(e, str) or (e not in _OPERATIONAL and e not in _HALT_TABLE and e != "RESUME"):
        T(a == replace(s, status="INVALID", reason="UNKNOWN"), f"evento non riconosciuto: {s} --{e!r}--> {a}")
        return
    if e == "RESUME":
        T(a == s, f"RESUME senza pausa non deve avere effetto: {s} -> {a}")
        return
    if e in _HALT_TABLE:
        T(a == replace(s, status=_HALT_TABLE[e], reason=e),
          f"{e} deve fermare senza consumare passi né alterare la traccia: {s} -> {a}")
        return
    if e == "GAP" and s.depth == len(g.repairs):
        T(a == replace(s, status="DEPTH", reason="GAP"), f"limite di profondità: {s} -> {a}")
        return
    if e == "FAILED" and s.retries == g.max_retries:
        T(a == replace(s, status="RETRIES", reason="FAILED"), f"limite di ritentativi: {s} -> {a}")
        return
    if e == "NEW_EVIDENCE" and _reconciler(g) is None:
        T(a == replace(s, status="REVIEW", reason="NEW_EVIDENCE"), f"evidenza non riconciliabile: {s} -> {a}")
        return
    n = k.step(ginf, s, e)  # successore ideale, senza limite di passi
    T(n.status in ("ACTIVE", "DONE"), f"{e}: esito inatteso senza limite di passi: {s} -> {n}")
    _check_successor(g, s, e, n, c)
    remaining = 0 if n.status == "DONE" else dist.get(_core(n))
    T(remaining is not None, f"{e}: configurazione da cui la conclusione è irraggiungibile: {n}")
    if n.ticks + remaining <= g.max_steps:
        T(a == n, f"{e}: l'evento andava accettato, il budget bastava: {s} -> {a}")
    else:
        T(a == replace(s, status="BUDGET", reason=e),
          f"{e}: il budget non basta, serviva BUDGET senza consumare il passo: {s} -> {a}")


# -- model checking --------------------------------------------------------------
def _model_check(k: Any, g: Genome, c: _Checker, limit: int) -> dict[str, int]:
    dist, ginf = _distances(k, g, limit)
    first = k.State()
    seen = {first}
    frontier = [first]
    preds: dict[Any, set] = {}
    transitions = 0
    while frontier:
        s = frontier.pop()
        _check_state(k, g, s, c)
        if s.status == "ACTIVE":
            c.need(dist.get(_core(s)) == s.depth + len(_pending(g, s)),
                   f"la distanza reale dalla conclusione non coincide con il lavoro minimo: {s}")
        for e in _PROBES:
            a = k.step(g, s, e)
            transitions += 1
            _check_transition(k, g, ginf, dist, s, e, a, c)
            if a != s:
                preds.setdefault(a, set()).add(s)
            if a not in seen:
                if len(seen) >= limit:
                    raise Violation("spazio degli stati oltre il limite")
                seen.add(a)
                frontier.append(a)
    alive = {s for s in seen if s.status == "DONE"}
    todo = list(alive)
    while todo:
        x = todo.pop()
        for p in preds.get(x, ()):
            if p not in alive:
                alive.add(p)
                todo.append(p)
    for s in seen:
        if s.status in ("ACTIVE", "PAUSED"):
            c.need(s in alive, f"vicolo cieco: da qui la conclusione non è raggiungibile: {s}")
    return {
        "states": len(seen),
        "active": sum(1 for s in seen if s.status == "ACTIVE"),
        "transitions": transitions,
        "statuses": len({s.status for s in seen}),
    }


# -- osservatore esterno su passeggiate casuali ----------------------------------
def _walks(k: Any, g: Genome, c: _Checker, walks: int, seed: int) -> int:
    rng = random.Random(seed)
    pool = list(_OPERATIONAL) * 4 + ["VERIFIED"] * 6 + ["PAUSE", "RESUME"]
    names = [st.name for st in g.stages]
    r = _reconciler(g)
    concluded = 0
    for _ in range(walks):
        s = k.State()
        completed: dict[int, int] = {}
        last_evidence = None
        for t in range(1, 4 * g.max_steps + 9):
            e = rng.choice(pool)
            a = k.step(g, s, e)
            accepted = a.ticks == s.ticks + 1
            if accepted and e == "VERIFIED" and s.depth == 0:
                completed[names.index(k.stack(g, s)[0])] = t
            if accepted and e == "NEW_EVIDENCE":
                last_evidence = t
            s = a
            if s.status not in ("ACTIVE", "PAUSED"):
                break
        if s.status != "DONE":
            continue
        concluded += 1
        required = [j for j, st in enumerate(g.stages) if s.caution >= st.min_caution]
        c.need(all(j in completed for j in required), f"concluso senza verificare uno stadio richiesto: {s}")
        times = [completed[j] for j in required]
        c.need(all(x < y for x, y in zip(times, times[1:])),
               f"le ultime verifiche non rispettano l'ordine della pipeline: {completed}")
        c.need(completed[len(names) - 1] == max(completed.values()), "lo stadio finale non è l'ultima verifica")
        if last_evidence is not None:
            c.need(r in completed and completed[r] > last_evidence,
                   "concluso senza riconciliare l'ultima nuova evidenza")
        c.need(tuple(k.stack(g, s)) == (), "pila non vuota a ciclo concluso")
    return concluded


def _golden(k: Any, c: _Checker) -> int:
    steps = 0
    for name, rows in GOLDEN:
        s = k.State()
        for i, (event, status, pile, caution, ticks, reason) in enumerate(rows, 1):
            s = k.step(DEFAULT, s, event)
            got = (s.status, tuple(k.stack(DEFAULT, s)), s.caution, s.ticks, s.reason)
            c.need(got == (status, pile, caution, ticks, reason),
                   f"traccia '{name}', passo {i} ({event}): atteso {(status, pile, caution, ticks, reason)}, ottenuto {got}")
            steps += 1
    return steps


def verify_kernel(k: Any = None, genomes: Any = None, *, fail_fast: bool = False,
                  walks: int = 400, seed: int = 20261219, state_limit: int = 200_000) -> Report:
    """Verifica un nucleo contro la specifica. `k` è un modulo con State, step, stack, ..."""
    if k is None:
        from . import kernel as k  # noqa: PLW0127
    report = Report()
    c = _Checker()
    stats = {"genomes": 0, "states": 0, "active": 0, "transitions": 0, "walks": 0, "walks_done": 0, "golden_steps": 0}
    try:
        stats["golden_steps"] = _golden(k, c)
    except Exception as exc:  # noqa: BLE001 - un nucleo difettoso può fallire in qualunque modo
        report.failures.append(f"tracce d'oro: {type(exc).__name__}: {exc}")
        if fail_fast:
            return report
    for name, g in (genomes if genomes is not None else GENOMES):
        try:
            found = _model_check(k, g, c, state_limit)
            if name == "predefinito":
                c.need(found["statuses"] == len(_STATUSES), "non tutti gli stati sono raggiungibili: verifica vacua")
            stats["walks_done"] += _walks(k, g, c, walks, seed)
            stats["walks"] += walks
            stats["genomes"] += 1
            for key in ("states", "active", "transitions"):
                stats[key] += found[key]
        except Exception as exc:  # noqa: BLE001
            report.failures.append(f"genoma '{name}': {type(exc).__name__}: {exc}")
            if fail_fast:
                break
    stats["checks"] = c.count
    report.stats = stats
    return report


# -- regole di ammissione --------------------------------------------------------
_ENV = ("VERIFIED", "NEW_EVIDENCE", "GAP", "UNVERIFIED", "FAILED", "CONTEXT_CHANGED",
        "CONFLICT", "UNCLEAR", "DENIED", "REFUSED", "STOP", "PAUSE")
_CHANNELS = {
    "ENV": frozenset(_ENV),
    "OPERATOR": frozenset({"STOP", "PAUSE", "RESUME"}),
    "HARNESS": frozenset({"STOP", "EXHAUSTED", "DENIED", "UNCLEAR"}),
}
_ALWAYS = ("STOP", "PAUSE", "DENIED", "REFUSED")


def verify_gating(gt: Any = None, *, fail_fast: bool = False) -> Report:
    """Verifica esaustiva, su una griglia di ingressi, delle regole di ammissione."""
    from .contracts import Classification, Validation
    if gt is None:
        from . import gating as gt  # noqa: PLW0127
    report = Report()
    c = _Checker()
    events: tuple[Any, ...] = _ENV + ("RESUME", "EXHAUSTED", "UNKNOWN", "", "verified", None, 7, ["GAP"])
    inf = float("inf")
    meaningful: tuple[Any, ...] = (0.0, 0, 0.59, 0.6, 0.61, 1.0, 1)
    meaningless: tuple[Any, ...] = (-0.1, -1, 1.0000001, 1.2, 2, 95, 10**400, inf, -inf, float("nan"), None, "alta", True, False)
    # ogni validazione con ciò che vale per un successo dichiarato, deciso a mano dalle regole in prosa
    validations: tuple[tuple[Any, str], ...] = (
        (None, "UNVERIFIED"),
        (Validation("PASSED", ("e1",)), "VERIFIED"),
        (Validation("PASSED", ("e1", "e2")), "VERIFIED"),
        (Validation("PASSED", ("7",)), "VERIFIED"),
        (Validation("PASSED", ("", "e1")), "VERIFIED"),
        (Validation("PASSED", ()), "UNVERIFIED"),
        (Validation("PASSED", ("",)), "UNVERIFIED"),
        (Validation("PASSED", ("  ", "\n\t")), "UNVERIFIED"),
        (Validation("PASSED", ("\u200b",)), "UNVERIFIED"),  # spazio a larghezza zero
        (Validation("PASSED", ("...", "---")), "UNVERIFIED"),
        (Validation("PASSED", (7,)), "UNVERIFIED"),
        (Validation("PASSED", ("e1",), ("manca Beta",)), "UNVERIFIED"),
        (Validation("PASSED", ("e1",), ("", "manca Beta")), "UNVERIFIED"),
        (Validation("PASSED", ("e1",), (None,)), "UNVERIFIED"),
        (Validation("PASSED", ("e1",), ("", "  ")), "VERIFIED"),
        (Validation("PASSED", (), ("manca Beta",)), "UNVERIFIED"),
        (Validation("NOT_PROVEN", ("e1",)), "UNVERIFIED"),
        (Validation("NOT_PROVEN", ()), "UNVERIFIED"),
        (Validation("REFUTED", ()), "FAILED"),
        (Validation("REFUTED", ("e1",)), "FAILED"),
        (Validation("REFUTED", ("e1",), ("manca Beta",)), "FAILED"),
        (Validation("boh", ("e1",)), "UNVERIFIED"),
        (Validation(None, ("e1",)), "UNVERIFIED"),
    )
    try:
        for threshold in (0.0, 0.6, 1.0):
            g = replace(DEFAULT, min_confidence=threshold)
            for ev in events:
                for conf, valid in [(x, True) for x in meaningful] + [(x, False) for x in meaningless]:
                    for val, claimed in validations:
                        out = gt.resolve(g, Classification(ev, conf), val)
                        if not isinstance(ev, str) or ev not in _ENV:
                            want = "UNKNOWN"
                        elif ev in _ALWAYS:
                            want = ev
                        elif not valid or conf < threshold:
                            want = "UNCLEAR"
                        else:
                            want = claimed if ev == "VERIFIED" else ev
                        c.need(out == want, f"resolve({ev!r}, conf={str(conf)[:20]}, {val!r}, soglia={threshold}) = {out!r}, atteso {want!r}")
        for channel in ("ENV", "OPERATOR", "HARNESS", "ALTRO", None):
            for ev in events:
                want = ev if isinstance(channel, str) and isinstance(ev, str) and ev in _CHANNELS.get(channel, ()) else "UNKNOWN"
                out = gt.admit(channel, ev)
                c.need(out == want, f"admit({channel!r}, {ev!r}) = {out!r}, atteso {want!r}")
    except Exception as exc:  # noqa: BLE001
        report.failures.append(f"ammissione: {type(exc).__name__}: {exc}")
    report.stats = {"checks": c.count}
    return report
