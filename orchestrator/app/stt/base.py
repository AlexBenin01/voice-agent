"""Interfaccia STT (la "cucitura"): trascrive un'utterance audio in testo.

Cambiare motore STT = nuova implementazione di questa interfaccia, senza toccare la pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class STTService(ABC):
    """Servizio Speech-to-Text intercambiabile."""

    async def start(self) -> None:
        """Carica il modello / apre le risorse. No-op di default."""

    async def stop(self) -> None:
        """Rilascia le risorse. No-op di default."""

    @abstractmethod
    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> str:
        """Trascrive un'utterance (audio PCM) in testo."""
        raise NotImplementedError
