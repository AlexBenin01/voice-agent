"""Interfaccia TTS (la "cucitura"): sintetizza testo in audio.

Cambiare motore TTS (Piper → Qwen3-TTS) = nuova implementazione, senza toccare la pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class TTSService(ABC):
    """Servizio Text-to-Speech intercambiabile, pensato per output a livello di frase."""

    async def start(self) -> None:
        """Carica voci / apre le risorse. No-op di default."""

    async def stop(self) -> None:
        """Rilascia le risorse. No-op di default."""

    @abstractmethod
    def stream(self, text: str, *, language: str | None = None) -> AsyncIterator[bytes]:
        """Sintetizza `text` e produce chunk audio in streaming (per iniziare a parlare subito)."""
        raise NotImplementedError
