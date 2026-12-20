"""Riga di comando: python -m dcek <comando>."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .adapters import ManualActor, ManualClassifier, ManualValidator, Scripted, ScriptError
from .genome import Genome, GenomeError, default_genome, micro_to_eur
from .harness import Cycle, Harness, HarnessError, applied, audit, spent
from .kernel import INITIAL, Event, Status, current_goal, stack, state_to_dict, step
from .llm import Cards, ModelAdapters, ModelConfig, ModelConfigError, ModelError, make_client, notes_from
from .properties import verify_gating, verify_kernel
from .store import Kind, Store, StoreError


def _utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def _genome(path: str | None) -> Genome:
    return Genome.load(path) if path else default_genome()


def trace_rows(g: Genome, events: list[str]) -> list[dict[str, Any]]:
    """Traccia del nucleo puro su una sequenza di eventi simbolici."""
    s = INITIAL
    rows = []
    for i, e in enumerate(events, 1):
        before = s
        s = step(g, s, e)
        ignored = before.status != Status.ACTIVE and s == before
        rows.append({
            "n": i, "event": e, "ignored": ignored, "status": s.status,
            "goal": current_goal(g, s) if s.status == Status.ACTIVE else None,
            "stack": list(stack(g, s)), "caution": s.caution, "ticks": s.ticks,
            "retries": s.retries, "reason": s.reason,
        })
    return rows


def format_trace(g: Genome, events: list[str]) -> str:
    lines = [
        "| # | evento | stato | obiettivo corrente | pila | prudenza | passi | motivo |",
        "|---:|---|---|---|---|---:|---:|---|",
    ]
    for r in trace_rows(g, events):
        event = f"{r['event']} (ignorato)" if r["ignored"] else r["event"]
        lines.append(
            f"| {r['n']} | {event} | {r['status']} | {r['goal'] or '-'} | "
            f"[{', '.join(r['stack'])}] | {r['caution']} | {r['ticks']} | {r['reason'] or '-'} |"
        )
    return "\n".join(lines)


def _existing(path: str) -> Store:
    """Apre un registro che deve già esistere (i comandi di lettura non ne creano uno)."""
    if not Path(path).is_file():
        raise StoreError(f"registro non trovato: {path}")
    return Store(path)


def _status(store: Store) -> dict[str, Any]:
    cycle = Cycle(store)
    records = store.records()
    g, s, used = cycle.genome, cycle.state, spent(records)
    return {
        "registro": str(store.path),
        "stato": s.status,
        "motivo": s.reason,
        "obiettivo_corrente": current_goal(g, s) if s.status in (Status.ACTIVE, Status.PAUSED) else None,
        "pila": list(stack(g, s)),
        "prudenza": f"{s.caution}/{g.max_caution}",
        "passi": f"{s.ticks}/{g.max_steps}",
        "ritentativi": f"{s.retries}/{g.max_retries}",
        "profondita": f"{s.depth}/{len(g.repairs)}",
        "token": f"{used.tokens}/{g.budget.tokens}",
        "euro": f"{micro_to_eur(used.eur_micro)}/{micro_to_eur(g.budget.eur_micro)}",
        "righe": len(records),
        "azioni": sum(1 for r in records if r.kind == Kind.OUTCOME),
        "genoma": g.digest()[:16],
    }


def _print_status(store: Store, as_json: bool) -> None:
    info = _status(store)
    if as_json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return
    for key, value in info.items():
        if isinstance(value, list):
            value = " > ".join(value) if value else "-"
        print(f"{key.replace('_', ' ')}: {value if value not in (None, '') else '-'}")


def _cmd_genome(args: argparse.Namespace) -> int:
    print(json.dumps(_genome(args.genome).to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_trace(args: argparse.Namespace) -> int:
    events = [e for chunk in args.events for e in chunk.replace(",", " ").split()]
    g = _genome(args.genome)
    if args.json:
        print(json.dumps(trace_rows(g, events), ensure_ascii=False, indent=2))
    else:
        print(format_trace(g, events))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    genomes = [(Path(args.genome).name, Genome.load(args.genome))] if args.genome else None
    kernel = verify_kernel(genomes=genomes, walks=args.walks)
    gating = verify_gating()
    out = {
        "dcek": __version__,
        "result": "PASS" if kernel.ok and gating.ok else "FAIL",
        "kernel": {"failures": kernel.failures, **kernel.stats},
        "gating": {"failures": gating.failures, **gating.stats},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if kernel.ok and gating.ok else 1


def _model_setup(args: argparse.Namespace) -> tuple[ModelConfig, Cards, Any] | None:
    """Tutto ciò che può fallire in un ciclo con un modello, prima di aprire il registro."""
    if not args.model:
        if args.cards:
            raise ModelConfigError("--cards si usa solo insieme a --model")
        return None
    if not args.cards:
        raise ModelConfigError("--model richiede --cards: le schede che il modello può leggere")
    config, cards = ModelConfig.load(args.model), Cards.load(args.cards)
    client = make_client(config)
    client.check()  # credenziali e nome del modello, senza spendere token
    return config, cards, client


def _cmd_run(args: argparse.Namespace) -> int:
    kill = Path(args.kill_switch) if args.kill_switch else Path(str(args.db) + ".STOP")
    model = _model_setup(args)
    with Store(args.db) as store:
        fresh = not store.records()
        genome = Genome.load(args.genome) if args.genome else (default_genome() if fresh else None)
        if model:
            config, cards, client = model
            # gli appunti sono il registro stesso; l'unico strumento legge soltanto,
            # quindi un'azione interrotta si può ripetere
            roles = ModelAdapters(client, config, tools=[cards.spec()], read_only=True,
                                  notes=lambda: notes_from(store.records()), stop=kill.exists)
            harness = Harness(store, roles.actor, roles.classifier, roles.validator,
                              genome=genome, tools=cards.tools(), kill_switch=kill, inputs=roles.inputs)
            limit = args.max_actions
        elif args.script:
            script = Scripted.from_file(args.script)
            harness = Harness(store, script.actor, script.classifier, script.validator,
                              genome=genome, tools=script.tools(), kill_switch=kill)
            played = sum(1 for r in store.records() if r.kind == Kind.OUTCOME)
            limit = max(0, len(script.steps) - played)
            if args.max_actions is not None:
                limit = min(limit, args.max_actions)
        else:
            capabilities = (genome or Cycle(store).genome).capabilities
            placeholders = {name: (lambda **_: "(non disponibile in modalità manuale)") for name in capabilities}
            harness = Harness(store, ManualActor(), ManualClassifier(), ManualValidator(),
                              genome=genome, tools=placeholders, kill_switch=kill)
            limit = args.max_actions
        harness.run(max_actions=limit)
        _print_status(store, args.json)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    with _existing(args.db) as store:
        _print_status(store, args.json)
    return 0


def _cmd_log(args: argparse.Namespace) -> int:
    with _existing(args.db) as store:
        records = store.records()
    if args.json:
        print(json.dumps([r.__dict__ for r in records], ensure_ascii=False, indent=2))
        return 0
    print("| riga | tipo | canale | evento | stato dopo | obiettivo | nota |")
    print("|---:|---|---|---|---|---|---|")
    for i, r in enumerate(records):
        p = r.payload
        note = p.get("note") or p.get("error") or (f"strumento negato: {p['denied_tool']}" if "denied_tool" in p else "")
        if r.kind == Kind.OUTCOME and not applied(records, i):
            note = "; ".join(filter(None, [note, "esito arrivato a ciclo sospeso o fermo: registrato, non applicato"]))
        elif r.kind == Kind.OUTCOME and not note:
            declared = (p.get("classification") or {}).get("event")
            if declared and declared != r.event:
                note = f"dichiarato {declared}, ammesso {r.event}"
        print(f"| {r.seq} | {r.kind} | {r.channel} | {r.event or '-'} | {r.state['status']} | {p.get('goal', '-')} | {note or '-'} |")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    with _existing(args.db) as store:
        problems = audit(store)
        rows = len(store.records())
    print(json.dumps({"registro": str(args.db), "righe": rows,
                      "result": "PASS" if not problems else "FAIL", "problemi": problems},
                     ensure_ascii=False, indent=2))
    return 0 if not problems else 1


def _cmd_operator(args: argparse.Namespace) -> int:
    command = {"stop": Event.STOP, "pause": Event.PAUSE, "resume": Event.RESUME}[args.cmd]
    if not Path(args.db).is_file():
        raise StoreError(f"registro non trovato: {args.db}")
    if command == Event.STOP:
        # prima il segnale più semplice: funziona anche se il registro è occupato
        Path(str(args.db) + ".STOP").write_text("stop richiesto dall'operatore\n", encoding="utf-8")
    with Store(args.db) as store:
        state = Cycle(store).operator(command)
        print(f"stato: {state.status}" + (f" (motivo: {state.reason})" if state.reason else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    _utf8()
    parser = argparse.ArgumentParser(prog="python -m dcek", description=f"DCEK-GES {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("genome", help="stampa un genoma in JSON (quello predefinito se non indicato)")
    p.add_argument("--genome")
    p.set_defaults(fn=_cmd_genome)

    p = sub.add_parser("trace", help="traccia del nucleo su una sequenza di eventi simbolici")
    p.add_argument("events", nargs="*")
    p.add_argument("--genome")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_trace)

    p = sub.add_parser("check", help="verifica esaustiva del nucleo e delle regole di ammissione")
    p.add_argument("--genome", help="verifica questo genoma invece di quelli di prova")
    p.add_argument("--walks", type=int, default=400)
    p.set_defaults(fn=_cmd_check)

    p = sub.add_parser("run", help="apre o riprende un ciclo")
    p.add_argument("--db", required=True)
    p.add_argument("--genome")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--script", help="copione JSON deterministico")
    mode.add_argument("--manual", action="store_true", help="staffetta manuale con un agente esterno")
    mode.add_argument("--model", help="configurazione JSON di un modello (richiede --cards)")
    p.add_argument("--cards", help="schede che il modello può leggere: cartella di file .txt/.md o file JSON")
    p.add_argument("--max-actions", type=int)
    p.add_argument("--kill-switch", help="file la cui presenza ferma il ciclo (predefinito: <db>.STOP)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_run)

    for name, text in (("status", "stato del ciclo"), ("log", "righe del registro"),
                       ("audit", "ricontrolla catena di hash e stati")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--db", required=True)
        if name != "audit":
            p.add_argument("--json", action="store_true")
        p.set_defaults(fn={"status": _cmd_status, "log": _cmd_log, "audit": _cmd_audit}[name])

    for name, text in (("stop", "ferma il ciclo"), ("pause", "sospende il ciclo"),
                       ("resume", "riprende un ciclo sospeso")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--db", required=True)
        p.set_defaults(fn=_cmd_operator)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except (GenomeError, HarnessError, StoreError, ScriptError, ModelConfigError, ModelError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
