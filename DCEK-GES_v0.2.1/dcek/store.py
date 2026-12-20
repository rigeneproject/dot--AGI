"""Registro persistente del ciclo: un log SQLite in sola aggiunta.

Un file = un ciclo. Lo stato non è mai salvato a parte: è il risultato di tutti gli
eventi registrati, e ogni riga riporta lo stato dopo l'evento per poterlo ricontrollare.

Garanzie
- Sola aggiunta: UPDATE e DELETE sono bloccati da trigger.
- Un solo scrittore alla volta: ogni aggiunta dichiara l'ultima riga che ha visto;
  se nel frattempo qualcun altro ha scritto, l'aggiunta fallisce (ConcurrencyError).
- Niente duplicati: ogni azione ha una chiave di idempotenza unica (DuplicateError).
- Catena di hash: rileva corruzioni e modifiche accidentali. Non è una difesa
  crittografica: chi può riscrivere il file può anche ricalcolare la catena.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# valore convenzionale del primo anello della catena: la lunghezza non cambia alcun comportamento
GENESIS = "0" * 64  # pragma: no mutate

_SCHEMA = """
CREATE TABLE IF NOT EXISTS log (
    seq       INTEGER PRIMARY KEY,
    ts        TEXT NOT NULL,
    kind      TEXT NOT NULL,
    channel   TEXT NOT NULL,
    event     TEXT,
    idem_key  TEXT UNIQUE,
    payload   TEXT NOT NULL,
    state     TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash      TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS log_no_update BEFORE UPDATE ON log
BEGIN SELECT RAISE(ABORT, 'log in sola aggiunta: UPDATE non ammesso'); END;
CREATE TRIGGER IF NOT EXISTS log_no_delete BEFORE DELETE ON log
BEGIN SELECT RAISE(ABORT, 'log in sola aggiunta: DELETE non ammesso'); END;
"""


class StoreError(Exception):
    """Errore del registro."""


class ConcurrencyError(StoreError):
    """Un altro scrittore ha aggiunto righe dopo l'ultima lettura."""


class DuplicateError(StoreError):
    """La chiave di idempotenza è già stata registrata."""


class Kind:
    START = "START"      # apertura del ciclo, con il genoma
    INTENT = "INTENT"    # un'azione sta per essere eseguita
    OUTCOME = "OUTCOME"  # esito di un'azione
    CONTROL = "CONTROL"  # comando dell'operatore o decisione dell'harness


@dataclass(frozen=True)
class Record:
    seq: int
    ts: str
    kind: str
    channel: str
    event: str | None
    idem_key: str | None
    payload: dict[str, Any]
    state: dict[str, Any]
    prev_hash: str
    hash: str


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def record_hash(prev_hash: str, seq: int, ts: str, kind: str, channel: str, event: str | None,
                idem_key: str | None, payload_text: str, state_text: str) -> str:
    body = canonical([prev_hash, seq, ts, kind, channel, event, idem_key, payload_text, state_text])
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, path: str | Path, *, timeout: float = 5.0) -> None:
        self.path = Path(path)
        try:
            self._con = sqlite3.connect(str(self.path), timeout=timeout, isolation_level=None)
            self._con.executescript(_SCHEMA)
        except sqlite3.Error as exc:
            raise StoreError(f"impossibile aprire il registro {self.path}: {exc}") from exc

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- lettura ---------------------------------------------------------------
    def _rows(self) -> list[tuple]:
        try:
            return self._con.execute(
                "SELECT seq, ts, kind, channel, event, idem_key, payload, state, prev_hash, hash "
                "FROM log ORDER BY seq"
            ).fetchall()
        except sqlite3.Error as exc:
            raise StoreError(f"registro illeggibile: {exc}") from exc

    def records(self) -> list[Record]:
        out = []
        for seq, ts, kind, channel, event, idem_key, payload, state, prev_hash, digest in self._rows():
            try:
                out.append(Record(seq, ts, kind, channel, event, idem_key,
                                  json.loads(payload), json.loads(state), prev_hash, digest))
            except json.JSONDecodeError as exc:
                raise StoreError(f"riga {seq}: contenuto non leggibile: {exc}") from exc
        return out

    def last(self) -> Record | None:
        records = self.records()
        return records[-1] if records else None

    # -- scrittura ---------------------------------------------------------------
    def append(self, *, expected_seq: int, ts: str, kind: str, channel: str, event: str | None,
               idem_key: str | None, payload: dict[str, Any], state: dict[str, Any]) -> Record:
        payload_text, state_text = canonical(payload), canonical(state)
        con = self._con
        try:
            con.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            raise StoreError(f"registro occupato: {exc}") from exc
        try:
            if idem_key is not None and con.execute(
                "SELECT 1 FROM log WHERE idem_key = ?", (idem_key,)
            ).fetchone():
                raise DuplicateError(f"già registrato: {idem_key}")
            row = con.execute("SELECT seq, hash FROM log ORDER BY seq DESC LIMIT 1").fetchone()
            last_seq, prev_hash = row if row else (0, GENESIS)
            if last_seq != expected_seq:
                raise ConcurrencyError(
                    f"il registro è alla riga {last_seq}, chi scrive aveva visto la riga {expected_seq}"
                )
            seq = last_seq + 1
            digest = record_hash(prev_hash, seq, ts, kind, channel, event, idem_key, payload_text, state_text)
            con.execute(
                "INSERT INTO log (seq, ts, kind, channel, event, idem_key, payload, state, prev_hash, hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (seq, ts, kind, channel, event, idem_key, payload_text, state_text, prev_hash, digest),
            )
            con.execute("COMMIT")
        except BaseException:
            # difensivo: SQLite può aver già annullato la transazione da solo, caso non riproducibile nei test
            if con.in_transaction:  # pragma: no mutate: condizione forzata a vera
                con.execute("ROLLBACK")
            raise
        return Record(seq, ts, kind, channel, event, idem_key, json.loads(payload_text),
                      json.loads(state_text), prev_hash, digest)

    # -- controllo di integrità ----------------------------------------------------
    def verify_chain(self) -> list[str]:
        """Problemi trovati nella catena: numerazione, collegamenti, impronte."""
        problems = []
        prev = GENESIS
        for i, (seq, ts, kind, channel, event, idem_key, payload, state, prev_hash, digest) in enumerate(self._rows(), 1):
            if seq != i:
                problems.append(f"riga {seq}: numerazione non contigua (attesa {i})")
            if prev_hash != prev:
                problems.append(f"riga {seq}: collegamento alla riga precedente spezzato")
            if record_hash(prev_hash, seq, ts, kind, channel, event, idem_key, payload, state) != digest:
                problems.append(f"riga {seq}: il contenuto non corrisponde all'impronta")
            prev = digest
        return problems
