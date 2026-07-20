"""TTS locale via Piper (CPU). Veloce e a bassa latenza, niente audio sul tunnel.

Stub di scaffolding: la logica runtime va completata collegando Piper.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from .base import TTSService


class PiperTTS(TTSService):
    """TTS locale multilingua (voci IT/EN selezionabili)."""

    def __init__(
        self,
        voice_it: str = "it_IT-riccardo-x_low",
        voice_en: str = "en_US-amy-medium",
        default_lang: str = "it",
    ) -> None:
        self.voice_it = voice_it
        self.voice_en = voice_en
        self.default_lang = default_lang

    def _voice_for(self, language: str | None) -> str:
        lang = (language or self.default_lang).lower()
        return self.voice_en if lang.startswith("en") else self.voice_it

    async def stream(self, text: str, *, language: str | None = None) -> AsyncIterator[bytes]:
        # TODO(runtime): sintetizza con Piper la `_voice_for(language)` e yield dei chunk audio.
        raise NotImplementedError("Collegare Piper: testo -> voce -> chunk audio in streaming")
