"""Filtro anti-spazzatura per le trascrizioni STT (Whisper).

Whisper, su silenzio o rumore ambientale, "allucina": produce frasi inventate ricorrenti
("Grazie a tutti", "Sottotitoli e revisione a cura di ...") o loop degeneri di una parola
("alla scena, alla scena, alla scena, ..."). Pipecat scarta gia' le trascrizioni VUOTE, ma queste
sono NON vuote → arrivano al modello, che risponde "non ho capito" a raffica.

Questo processor va messo tra lo STT e l'aggregatore utente: scarta le trascrizioni-spazzatura
(non le inoltra), cosi' per il resto della pipeline e' come se non fosse stato detto nulla.
"""

from __future__ import annotations

import re

from loguru import logger
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_PUNCT_RE = re.compile(r"[^0-9a-zàèéìòùáéíóúäöüç\s]+")
_SPACE_RE = re.compile(r"\s+")

# Allucinazioni note di Whisper (forma normalizzata: minuscolo, senza punteggiatura). Il match e'
# per uguaglianza o prefisso, quindi "Grazie a tutti, ok?" -> "grazie a tutti ok" viene preso.
_HALLUCINATIONS = (
    "grazie a tutti",
    "grazie per la visione",
    "grazie per l attenzione",
    "grazie per aver guardato",
    "sottotitoli e revisione a cura di",
    "sottotitoli creati dalla comunità",
    "sottotitoli a cura di",
    "buona giornata a tutti",
    "ci vediamo nel prossimo video",
)


def _normalize(text: str) -> str:
    return _SPACE_RE.sub(" ", _PUNCT_RE.sub(" ", text.lower())).strip()


def is_junk_transcription(text: str) -> bool:
    """True se la trascrizione e' quasi certamente un'allucinazione di Whisper (non parlato reale)."""
    norm = _normalize(text)
    if not norm:
        return True
    if any(norm == h or norm.startswith(h) for h in _HALLUCINATIONS):
        return True
    # Loop degenere: molte parole ma pochissime distinte (es. "alla scena" ripetuto 40 volte).
    words = norm.split()
    if len(words) >= 8 and len(set(words)) / len(words) <= 0.35:
        return True
    return False


class TranscriptFilter(FrameProcessor):
    """Scarta le TranscriptionFrame-spazzatura; inoltra tutto il resto invariato."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and is_junk_transcription(frame.text):
            logger.info(f"STT scartata (allucinazione): {frame.text[:70]!r}")
            return  # non inoltrare: per la pipeline equivale a trascrizione vuota
        await self.push_frame(frame, direction)
