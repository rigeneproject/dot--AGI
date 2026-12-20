"""Regole di ammissione: quale evento arriva al nucleo, e da quale canale.

Qui si decide che cosa autorizza un VERIFIED. Un successo dichiarato dal classificatore
vale solo se un validatore indipendente lo conferma con almeno un'evidenza leggibile e
senza lacune; altrimenti viene declassato. Gli eventi di arresto non vengono mai
declassati.
"""
from __future__ import annotations

from typing import Any

from .contracts import Classification, Validation, Verdict, has_content
from .genome import Genome
from .kernel import Event


class Channel:
    ENV = "ENV"            # esito di un'azione, classificato
    OPERATOR = "OPERATOR"  # comando della persona responsabile
    HARNESS = "HARNESS"    # decisione dell'harness (budget, kill switch, permessi, errori)


ADMITTED = {
    Channel.ENV: frozenset({
        Event.VERIFIED, Event.NEW_EVIDENCE, Event.GAP, Event.UNVERIFIED, Event.FAILED,
        Event.CONTEXT_CHANGED, Event.CONFLICT, Event.UNCLEAR,
        Event.DENIED, Event.REFUSED, Event.STOP, Event.PAUSE,
    }),
    Channel.OPERATOR: frozenset({Event.STOP, Event.PAUSE, Event.RESUME}),
    Channel.HARNESS: frozenset({Event.STOP, Event.EXHAUSTED, Event.DENIED, Event.UNCLEAR}),
}

# eventi che fermano il ciclo comunque, qualunque sia la confidenza dichiarata
ALWAYS_HONOURED = frozenset({Event.STOP, Event.PAUSE, Event.DENIED, Event.REFUSED})


def admit(channel: Any, event: Any) -> str:
    """Restituisce l'evento se quel canale può emetterlo, altrimenti UNKNOWN.

    In particolare RESUME non può arrivare dall'ambiente: un testo letto durante
    un'azione non può riattivare un ciclo in pausa.
    """
    if not isinstance(channel, str) or not isinstance(event, str):
        return Event.UNKNOWN
    if event in ADMITTED.get(channel, frozenset()):
        return event
    return Event.UNKNOWN


def _is_confidence(value: Any) -> bool:
    """Un numero non oltre 1. Più in alto (1.2, 95, infinito) non è una confidenza alta: è un errore.

    Sotto lo zero decide la soglia del genoma, che non è mai negativa. NaN non supera il confronto.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value <= 1


def _is_blank(gap: Any) -> bool:
    return isinstance(gap, str) and not gap.strip()


def _confirmed(validation: Validation) -> bool:
    """PASSED con almeno un'evidenza leggibile e nessuna lacuna dichiarata.

    Un validatore che approva e insieme elenca ciò che manca si contraddice: nel dubbio
    il successo non viene accreditato. Una voce vuota nell'elenco non è una lacuna.
    """
    return (validation.verdict == Verdict.PASSED
            and any(has_content(item) for item in validation.evidence)
            and all(_is_blank(gap) for gap in validation.gaps))


def resolve(genome: Genome, classification: Classification, validation: Validation | None) -> str:
    """Trasforma classificazione e validazione nell'evento da passare al nucleo."""
    event = admit(Channel.ENV, classification.event)
    if event == Event.UNKNOWN:
        return Event.UNKNOWN
    if event in ALWAYS_HONOURED:
        return event
    confidence = classification.confidence
    if not _is_confidence(confidence) or confidence < genome.min_confidence:
        return Event.UNCLEAR
    if event != Event.VERIFIED:
        return event
    if validation is None:
        return Event.UNVERIFIED
    if validation.verdict == Verdict.REFUTED:
        return Event.FAILED
    if _confirmed(validation):
        return Event.VERIFIED
    return Event.UNVERIFIED
