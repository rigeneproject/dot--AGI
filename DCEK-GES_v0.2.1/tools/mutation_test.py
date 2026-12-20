"""Mutation testing: quanto sono sensibili i controlli a un difetto nel codice?

Per ogni bersaglio si generano copie del sorgente con UN difetto ciascuna (un confronto
invertito, una costante spostata di uno, una condizione forzata, un'istruzione rimossa...)
e si esegue il relativo oracolo. Un mutante è "rilevato" se l'oracolo fallisce.
I mutanti sopravvissuti indicano comportamenti che nessun controllo fissa.

Bersagli e oracoli
  kernel   dcek/kernel.py   specifica eseguibile (properties.verify_kernel), nel processo
  gating   dcek/gating.py   specifica eseguibile (properties.verify_gating), nel processo
  contracts, harness, store, llm
           test unitari, originali e nuovi, in un sottoprocesso su una copia del progetto

Uso:  python tools/mutation_test.py [bersagli] [--json FILE] [--jobs N]

Un mutante rilevato perché un controllo è fallito e uno che ha solo fatto scadere il tempo o
impedito ai test di partire non valgono lo stesso: il rapporto li conta separatamente (`how`).

Una riga del sorgente che termina con "# pragma: no mutate" viene esclusa e contata a parte;
con "# pragma: no mutate: <descrizione>" si esclude solo il mutante con quella descrizione.
Va usato solo per mutanti equivalenti, cioè che non cambiano alcun comportamento osservabile,
e il motivo va scritto nella riga sopra. Il rapporto elenca ogni mutante escluso.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRAGMA = "# pragma: no mutate"

_COMPARE = {
    ast.Lt: (ast.LtE, ast.GtE), ast.LtE: (ast.Lt, ast.Gt),
    ast.Gt: (ast.GtE, ast.LtE), ast.GtE: (ast.Gt, ast.Lt),
    ast.Eq: (ast.NotEq,), ast.NotEq: (ast.Eq,),
    ast.In: (ast.NotIn,), ast.NotIn: (ast.In,),
    ast.Is: (ast.IsNot,), ast.IsNot: (ast.Is,),
}
_BINOP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.BitOr: ast.BitAnd, ast.BitAnd: ast.BitOr}
_SYMBOL = {
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
    ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not",
    ast.Add: "+", ast.Sub: "-", ast.BitOr: "|", ast.BitAnd: "&", ast.And: "and", ast.Or: "or",
}


class Mutator(ast.NodeTransformer):
    """Applica il mutante numero `target`; con target=None conta soltanto i punti di mutazione."""

    def __init__(self, target: int | None = None) -> None:
        self.target = target
        self.index = 0
        self.applied: tuple[int, str] | None = None
        self._in_function = 0

    def _site(self, node: ast.AST, variants: list[tuple[str, object]]) -> ast.AST:
        result = node
        for description, make in variants:
            if self.index == self.target:
                result = make()
                self.applied = (getattr(node, "lineno", 0), description)
            self.index += 1
        return result

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self._in_function += 1
        node.body = [self.visit(stmt) for stmt in node.body]  # non si toccano firma e annotazioni
        self._in_function -= 1
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is not None:
            node.value = self.visit(node.value)  # le annotazioni di tipo non si mutano
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        old = type(node.ops[0])

        def swap(new):
            def make():
                node.ops[0] = new()
                return node
            return make
        return self._site(node, [(f"{_SYMBOL[old]} diventa {_SYMBOL[new]}", swap(new))
                                 for new in _COMPARE.get(old, ())])

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        new = ast.Or if isinstance(node.op, ast.And) else ast.And

        def make():
            node.op = new()
            return node
        return self._site(node, [(f"{_SYMBOL[type(node.op)]} diventa {_SYMBOL[new]}", make)])

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return self._site(node, [("not rimosso", lambda: node.operand)])
        return node

    def _binop(self, node):
        new = _BINOP.get(type(node.op))
        if new is None:
            return node

        def make():
            node.op = new()
            return node
        return self._site(node, [(f"{_SYMBOL[type(node.op)]} diventa {_SYMBOL[new]}", make)])

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        return self._binop(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        value = node.value
        if isinstance(value, bool):
            return self._site(node, [(f"{value} diventa {not value}", lambda: ast.Constant(not value))])
        if isinstance(value, int):
            return self._site(node, [
                (f"{value} diventa {value + 1}", lambda: ast.Constant(value + 1)),
                (f"{value} diventa {value - 1}", lambda: ast.Constant(value - 1)),
            ])
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
            other = "max" if node.func.id == "min" else "min"

            def make():
                node.func = ast.Name(other, ast.Load())
                return node
            return self._site(node, [(f"{node.func.id} diventa {other}", make)])
        return node

    def _force(self, node):
        def force(value):
            def make():
                node.test = ast.Constant(value)
                return node
            return make
        return self._site(node, [("condizione forzata a vera", force(True)),
                                 ("condizione forzata a falsa", force(False))])

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        return self._force(node)

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        return self._force(node)

    def _drop(self, node: ast.stmt, what: str) -> ast.AST:
        if not self._in_function:
            return node
        return self._site(node, [(f"{what} rimosso", lambda: ast.Pass())])

    def visit_Return(self, node: ast.Return) -> ast.AST:
        self.generic_visit(node)
        return self._drop(node, "return")

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        return self._drop(node, "assegnamento")

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        node = self._binop(node)
        return self._drop(node, "aggiornamento")

    def visit_Raise(self, node: ast.Raise) -> ast.AST:
        self.generic_visit(node)
        return self._drop(node, "raise")

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return node  # docstring
        self.generic_visit(node)
        if isinstance(node.value, ast.Call):
            return self._drop(node, "chiamata")
        return node


def count_mutants(source: str) -> int:
    counter = Mutator(None)
    counter.visit(ast.parse(source))
    return counter.index


def make_mutant(source: str, target: int) -> tuple[ast.Module, int, str]:
    mutator = Mutator(target)
    tree = mutator.visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    assert mutator.applied is not None
    return tree, mutator.applied[0], mutator.applied[1]


# -- oracoli nel processo ------------------------------------------------------------
def _load(tree: ast.Module, name: str) -> types.ModuleType:
    module = types.ModuleType(f"dcek._mutant_{name}")
    module.__package__ = "dcek"
    sys.modules[module.__name__] = module
    exec(compile(tree, f"<mutante di {name}>", "exec"), module.__dict__)
    return module


# Un oracolo dice come il mutante è stato rilevato; stringa vuota se è sopravvissuto.
FAILED, ERROR, TIMEOUT = "controllo fallito", "errore di esecuzione", "tempo scaduto"


def _oracle_kernel(tree: ast.Module) -> str:
    from dcek.properties import verify_kernel
    try:
        return "" if verify_kernel(_load(tree, "kernel"), fail_fast=True, walks=150).ok else FAILED
    except Exception:  # noqa: BLE001 - un mutante che non si carica è rilevato
        return ERROR


def _oracle_gating(tree: ast.Module) -> str:
    from dcek.properties import verify_gating
    try:
        return "" if verify_gating(_load(tree, "gating")).ok else FAILED
    except Exception:  # noqa: BLE001
        return ERROR


# -- oracolo in sottoprocesso ---------------------------------------------------------
class Sandbox:
    """Copia del progetto su cui scrivere un mutante ed eseguire i test unitari."""

    def __init__(self, relative: str, tests: list[str]) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="dcek_mut_"))
        for name in ("dcek", "tests", "tests_v021", "esempi", "tools"):
            shutil.copytree(ROOT / name, self.dir / name, ignore=shutil.ignore_patterns("__pycache__"))
        self.file = self.dir / relative
        self.original = self.file.read_text(encoding="utf-8")
        self.tests = tests
        self.timeout = 120.0  # per la prima esecuzione, sul sorgente originale

    def killed(self, tree: ast.Module | None) -> str:
        self.file.write_text(ast.unparse(tree) if tree is not None else self.original, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, "-B", "tools/run_tests.py", "--only", *self.tests],
                                  cwd=self.dir, capture_output=True, timeout=self.timeout)
            return {0: "", 1: FAILED}.get(done.returncode, ERROR)
        except subprocess.TimeoutExpired:
            return TIMEOUT
        finally:
            self.file.write_text(self.original, encoding="utf-8")

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


TARGETS = {
    "kernel": ("dcek/kernel.py", "process", _oracle_kernel),
    "gating": ("dcek/gating.py", "process", _oracle_gating),
    "contracts": ("dcek/contracts.py", "subprocess",
                  ["tests_v021.test_contracts", "tests.test_gating", "tests.test_harness", "tests.test_llm"]),
    "harness": ("dcek/harness.py", "subprocess",
                ["tests_v021.test_harness", "tests.test_harness", "tests.test_cli", "tests_v021.test_cli"]),
    "store": ("dcek/store.py", "subprocess", ["tests.test_store", "tests.test_harness"]),
    "llm": ("dcek/llm.py", "subprocess", ["tests_v021.test_llm", "tests.test_llm"]),
}


def run_target(name: str, jobs: int) -> dict:
    relative, mode, oracle = TARGETS[name]
    source = (ROOT / relative).read_text(encoding="utf-8")
    lines = source.splitlines()
    # riga -> None (tutti i mutanti della riga) oppure la sola descrizione esclusa
    pragmas = {}
    for i, line in enumerate(lines, 1):
        if PRAGMA in line:
            only = line.split(PRAGMA, 1)[1].strip()
            pragmas[i] = only[1:].strip() if only.startswith(":") else None
    total = count_mutants(source)
    started = time.time()
    plan = []
    excluded = []
    for target in range(total):
        tree, lineno, description = make_mutant(source, target)
        entry = {"line": lineno, "mutation": description, "source": lines[lineno - 1].strip() if lineno else ""}
        skip = lineno in pragmas and pragmas[lineno] in (None, description)
        (excluded if skip else plan).append((tree, entry))

    if mode == "process":
        if oracle(ast.parse(source)):
            raise SystemExit(f"{name}: l'oracolo fallisce già sul sorgente originale")
        results = [oracle(tree) for tree, _ in plan]
    else:
        boxes = [Sandbox(relative, oracle) for _ in range(max(1, jobs))]
        try:
            before = time.time()
            if boxes[0].killed(ast.parse(source)):
                raise SystemExit(f"{name}: i test falliscono già sul sorgente originale")
            # un mutante che entra in un ciclo infinito va fermato, ma con largo margine sulla
            # durata normale: le esecuzioni in parallelo sono più lente di quella misurata qui
            limit = max(30.0, 8 * (time.time() - before))
            for box in boxes:
                box.timeout = limit
            free = list(boxes)

            def work(tree: ast.Module) -> str:
                box = free.pop()
                try:
                    return box.killed(tree)
                finally:
                    free.append(box)
            with ThreadPoolExecutor(max_workers=len(boxes)) as pool:
                results = list(pool.map(work, [tree for tree, _ in plan]))
                # un tempo scaduto può dipendere dal carico della macchina: si riprova con il doppio
                for box in boxes:
                    box.timeout = 2 * limit
                slow = [i for i, how in enumerate(results) if how == TIMEOUT]
                for i, how in zip(slow, pool.map(work, [plan[i][0] for i in slow])):
                    results[i] = how
        finally:
            for box in boxes:
                box.close()

    survivors = [entry for (_, entry), how in zip(plan, results) if not how]
    killed = len(plan) - len(survivors)
    return {
        "target": relative,
        "mutants": len(plan),
        "killed": killed,
        "how": {how: results.count(how) for how in (FAILED, ERROR, TIMEOUT)},
        "survived": len(survivors),
        "excluded_as_equivalent": len(excluded),
        "score": round(killed / len(plan), 4) if plan else 1.0,
        "seconds": round(time.time() - started, 1),
        "survivors": survivors,
        "timeouts": [entry for (_, entry), how in zip(plan, results) if how == TIMEOUT],
        "excluded": [entry for _, entry in excluded],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mutation testing di DCEK-GES 0.2.1")
    parser.add_argument("targets", nargs="*", choices=[*TARGETS, []], help="predefinito: tutti")
    parser.add_argument("--json", help="scrive il rapporto completo in questo file")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    report = {}
    for name in args.targets or list(TARGETS):
        result = run_target(name, args.jobs)
        report[name] = result
        print(f"{name}: {result['killed']}/{result['mutants']} mutanti rilevati "
              f"({result['score']:.1%}), {result['excluded_as_equivalent']} esclusi come equivalenti, "
              f"{result['seconds']} s")
        for s in result["survivors"]:
            print(f"   SOPRAVVISSUTO riga {s['line']}: {s['mutation']}  |  {s['source']}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
