"""Il registro: sola aggiunta, un solo scrittore, niente duplicati, catena verificabile."""
from __future__ import annotations

import sqlite3
import unittest
from dataclasses import FrozenInstanceError

from dcek.store import ConcurrencyError, DuplicateError, Kind, Store, StoreError, canonical

from .support import TempCase


def add(store: Store, expected: int, key: str | None = None, **payload):
    return store.append(expected_seq=expected, ts="2026-12-19T00:00:00+00:00", kind=Kind.CONTROL,
                        channel="HARNESS", event=None, idem_key=key, payload=payload, state={"n": expected + 1})


class StoreGuarantees(TempCase):
    def test_rows_are_numbered_and_chained(self):
        store = self.store()
        first, second = add(store, 0, nota="uno"), add(store, 1, nota="due")
        self.assertEqual((first.seq, second.seq), (1, 2))
        self.assertEqual(second.prev_hash, first.hash)
        self.assertEqual(store.verify_chain(), [])
        self.assertEqual([r.payload["nota"] for r in store.records()], ["uno", "due"])

    def test_log_survives_reopening(self):
        store = self.store()
        add(store, 0, nota="persistente")
        store.close()
        again = self.store()
        self.assertEqual(again.last().payload, {"nota": "persistente"})
        self.assertEqual(again.verify_chain(), [])

    def test_update_and_delete_are_refused(self):
        store = self.store()
        add(store, 0)
        raw = sqlite3.connect(str(self.db))
        self.addCleanup(raw.close)
        with self.assertRaises(sqlite3.DatabaseError):
            raw.execute("UPDATE log SET payload = '{}' WHERE seq = 1")
        with self.assertRaises(sqlite3.DatabaseError):
            raw.execute("DELETE FROM log")
        self.assertEqual(len(store.records()), 1)

    def test_a_stale_writer_cannot_append(self):
        one, two = self.store(), self.store()
        add(one, 0)
        add(two, 1)
        with self.assertRaises(ConcurrencyError):
            add(one, 1)  # 'one' crede che l'ultima riga sia ancora la 1
        self.assertEqual([r.seq for r in one.records()], [1, 2])
        self.assertEqual(one.verify_chain(), [])

    def test_an_idempotency_key_is_accepted_once(self):
        store = self.store()
        add(store, 0, key="outcome:1")
        with self.assertRaises(DuplicateError):
            add(store, 1, key="outcome:1")
        with self.assertRaises(DuplicateError):
            add(store, 0, key="outcome:1")  # anche se chi riprova ha una vista vecchia
        self.assertEqual(len(store.records()), 1)

    def test_tampering_is_detected(self):
        store = self.store()
        add(store, 0, nota="originale")
        add(store, 1, nota="seconda")
        raw = sqlite3.connect(str(self.db))
        self.addCleanup(raw.close)
        raw.execute("DROP TRIGGER log_no_update")
        raw.execute("UPDATE log SET payload = '{\"nota\":\"alterata\"}' WHERE seq = 1")
        raw.commit()
        problems = store.verify_chain()
        self.assertTrue(any("riga 1" in p for p in problems), problems)


class StoreEdges(TempCase):
    def test_an_empty_log_has_no_last_row(self):
        store = self.store()
        self.assertIsNone(store.last())
        self.assertEqual(store.records(), [])
        self.assertEqual(store.verify_chain(), [])

    def test_rows_read_back_are_immutable(self):
        store = self.store()
        row = add(store, 0)
        with self.assertRaises(FrozenInstanceError):
            row.seq = 9  # type: ignore[misc]
        self.assertEqual(store.last(), row)

    def test_the_canonical_form_ignores_key_order_and_keeps_text_readable(self):
        self.assertEqual(canonical({"b": 1, "a": {"d": 2, "c": 3}}), canonical({"a": {"c": 3, "d": 2}, "b": 1}))
        self.assertEqual(canonical({"nota": "è così"}), '{"nota":"è così"}')

    def test_a_log_that_cannot_be_opened_is_an_error(self):
        with self.assertRaises(StoreError):
            Store(self.dir / "cartella_assente" / "ciclo.sqlite")

    def test_the_context_manager_yields_the_store_and_closes_it(self):
        with Store(self.db) as store:
            self.assertIsInstance(store, Store)
            add(store, 0)
        with self.assertRaises(StoreError):
            store.records()

    def test_a_closed_store_refuses_to_read(self):
        store = Store(self.db)
        store.close()
        with self.assertRaises(StoreError):
            store.records()

    def test_unreadable_content_is_an_error_not_a_guess(self):
        store = self.store()
        add(store, 0)
        raw = sqlite3.connect(str(self.db))
        self.addCleanup(raw.close)
        raw.execute("DROP TRIGGER log_no_update")
        raw.execute("UPDATE log SET payload = 'non è JSON' WHERE seq = 1")
        raw.commit()
        with self.assertRaises(StoreError):
            store.records()

    def test_a_log_held_by_another_writer_is_reported_as_busy(self):
        self.store()  # crea lo schema
        holder = sqlite3.connect(str(self.db), isolation_level=None)
        self.addCleanup(holder.close)
        holder.execute("BEGIN IMMEDIATE")
        waiting = Store(self.db, timeout=0.1)
        self.addCleanup(waiting.close)
        with self.assertRaises(StoreError) as caught:
            add(waiting, 0)
        self.assertNotIsInstance(caught.exception, (ConcurrencyError, DuplicateError))
        holder.execute("ROLLBACK")
        self.assertEqual(add(waiting, 0).seq, 1)

    def test_a_missing_row_breaks_numbering_and_links(self):
        store = self.store()
        for i in range(3):
            add(store, i)
        raw = sqlite3.connect(str(self.db))
        self.addCleanup(raw.close)
        raw.execute("DROP TRIGGER log_no_delete")
        raw.execute("DELETE FROM log WHERE seq = 2")
        raw.commit()
        problems = store.verify_chain()
        self.assertTrue(any("numerazione non contigua" in p for p in problems), problems)
        self.assertTrue(any("collegamento" in p for p in problems), problems)

    def test_a_row_moved_to_another_position_breaks_only_what_it_should(self):
        store = self.store()
        add(store, 0)
        add(store, 1)
        raw = sqlite3.connect(str(self.db))
        self.addCleanup(raw.close)
        raw.execute("DROP TRIGGER log_no_update")
        raw.execute("UPDATE log SET prev_hash = ? WHERE seq = 2", ("f" * 64,))
        raw.commit()
        problems = store.verify_chain()
        self.assertTrue(any("riga 2" in p and "collegamento" in p for p in problems), problems)
        self.assertFalse(any("numerazione" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
