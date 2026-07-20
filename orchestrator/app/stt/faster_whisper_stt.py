"""STT locale via faster-whisper (CTranslate2). L'audio non attraversa il tunnel.

Stub di scaffolding: la logica runtime va completata collegando `faster_whisper`.
"""

from __future__ import annotations

from .base import STTService


class FasterWhisperSTT(STTService):
    """Implementazione STT locale (multilingua IT+EN), bassa latenza per frasi brevi."""

    def __init__(
        self,
        model: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "auto",
        language: str | None = None,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = None  # caricato in start()

    async def start(self) -> None:
        # Import pesante isolato qui per non gravare sull'import del package.
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_name, device=self.device, compute_type=self.compute_type
        )

    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> str:
        # TODO(runtime): decodifica `audio` (PCM) -> self._model.transcribe(...) -> testo.
        raise NotImplementedError("Collegare faster-whisper: audio PCM -> segments -> testo")
