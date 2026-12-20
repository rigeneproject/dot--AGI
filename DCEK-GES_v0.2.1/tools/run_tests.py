"""Esegue i tre gruppi di test tenendoli separati.

  originali   tests/                  i test della 0.2, identici byte per byte
  v0.2.1      tests_v021/             i test delle regole nuove
  revisore    tests_revisore/R2bis/   gli script del revisore esterno, eseguiti come sono

Uso:  python -B tools/run_tests.py [--json FILE]
      python -B tools/run_tests.py --only MODULO...   (usato dal mutation testing)

Due test originali descrivono una regola che la 0.2.1 ha cambiato di proposito. Non sono
stati modificati: sono elencati in CHANGED, e qui si controlla che falliscano quelli e
nessun altro. Se uno di loro tornasse a passare, l'elenco sarebbe sbagliato e lo si dice.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FINGERPRINTS = ROOT / "impronte_test.txt"
REVIEWER = ROOT / "tests_revisore" / "R2bis"
_WHY = ("dà per riuscito l'obiettivo 'classifica' dopo la lettura di una scheda su tre: è il rilievo 6. "
        "Il sostituto, con tutte le schede, è in tests_v021/test_cli.py")
CHANGED = {
    "tests.test_cli.WithAModel.test_a_cycle_runs_to_done_and_passes_the_audit": _WHY,
    "tests.test_cli.WithAModel.test_a_run_can_be_limited_and_taken_up_again": _WHY,
}


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def execute(tests, *, failfast: bool = False) -> unittest.TestResult:
    runner = unittest.TextTestRunner(stream=io.StringIO(), failfast=failfast, verbosity=0)
    return runner.run(unittest.TestSuite(tests))


def broken(result: unittest.TestResult) -> set[str]:
    """I test non riusciti; un sottotest fallito conta per il suo test."""
    return {getattr(case, "test_case", case).id() for case, _ in result.failures + result.errors}


def only(modules: list[str]) -> int:
    """0 se passano tutti, 1 se un controllo fallisce, 3 se un modulo non si carica nemmeno."""
    loader = unittest.TestLoader()
    tests = [t for t in flatten(loader.loadTestsFromNames(modules)) if t.id() not in CHANGED]
    if loader.errors:
        return 3
    return 0 if execute(tests, failfast=True).wasSuccessful() else 1


def changed_files() -> list[str]:
    """I file dei test originali e del revisore che non corrispondono più alla loro impronta."""
    expected = dict(reversed(line.split("  ", 1)) for line in FINGERPRINTS.read_text(encoding="utf-8").splitlines())
    present = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for folder in ("tests", "tests_revisore") for p in sorted((ROOT / folder).rglob("*"))
               if p.is_file() and "__pycache__" not in p.parts}
    return sorted(name for name in expected.keys() | present.keys() if expected.get(name) != present.get(name))


def group(folder: str) -> tuple[int, set[str], str]:
    loader = unittest.TestLoader()
    tests = list(flatten(loader.discover(str(ROOT / folder), top_level_dir=str(ROOT))))
    result = execute(tests)
    return len(tests), broken(result), "\n".join(text for _, text in result.failures + result.errors)


def reviewer() -> dict:
    def script(name: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", "-X", "utf8", str(REVIEWER / name), *args],
                              cwd=ROOT, capture_output=True, text=True, encoding="utf-8")

    criteria = script("criteri.py", str(ROOT))
    coverage = script("copertura.py", str(ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "copertura.json"
        path.write_text(coverage.stdout, encoding="utf-8")
        admitted = script("criterio_copertura.py", str(path))
    cases = json.loads(coverage.stdout)["results"] if coverage.returncode == 0 else []
    genuine = [c for c in cases if c["case"] == "citazioni_autentiche"]
    return {
        "criteri": criteria.stderr.strip().splitlines()[-1],
        "criteri_ok": criteria.returncode == 0,
        "copertura_ok": coverage.returncode == 0 and admitted.returncode == 0,
        "combinazioni_incomplete_ammesse": sum(bool(c["missing"]) and c["event"] == "VERIFIED" for c in genuine),
        "combinazione_completa": next((c["event"] for c in genuine if not c["missing"]), None),
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Test di DCEK-GES 0.2.1, gruppo per gruppo")
    parser.add_argument("--only", nargs="+", metavar="MODULO", help="solo questi moduli, senza i test in CHANGED")
    parser.add_argument("--json", help="scrive il rapporto in questo file")
    args = parser.parse_args(argv)
    if args.only:
        return only(args.only)
    touched = changed_files()
    old, old_broken, old_text = group("tests")
    new, new_broken, new_text = group("tests_v021")
    report = {
        "file_originali_e_del_revisore_modificati": touched,
        "originali": {"eseguiti": old, "passati": old - len(old_broken),
                      "falliti_per_regola_cambiata": {name: CHANGED[name] for name in sorted(old_broken & CHANGED.keys())},
                      "falliti_inattesi": sorted(old_broken - CHANGED.keys()),
                      "attesi_falliti_ma_passati": sorted(CHANGED.keys() - old_broken)},
        "v0.2.1": {"eseguiti": new, "passati": new - len(new_broken), "falliti": sorted(new_broken)},
        "revisore": reviewer(),
    }
    ok = (not touched and old_broken == CHANGED.keys() and not new_broken
          and report["revisore"]["criteri_ok"] and report["revisore"]["copertura_ok"])
    report = {"result": "PASS" if ok else "FAIL", **report}
    if old_broken - CHANGED.keys():
        print(old_text, file=sys.stderr)
    if new_broken:
        print(new_text, file=sys.stderr)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
