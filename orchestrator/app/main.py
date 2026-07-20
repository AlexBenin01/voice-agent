"""Entrypoint dell'orchestrator: assembla la pipeline Pipecat.

Pipeline (hot path):
    transport.in → Silero VAD → STT (faster-whisper) → DataPizzaLLMService → TTS (Piper)
                 → transport.out,  con barge-in (interrompe TTS + cancella LLM).

Stub di scaffolding: l'assemblaggio runtime di Pipecat va completato. I moduli core
(config, memoria, context assembler) sono invece già funzionanti e testati.
"""

from __future__ import annotations

from app.agent.agent_factory import build_agent
from app.config import Settings
from app.memory.context_assembler import ContextAssembler
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory
from app.stt.faster_whisper_stt import FasterWhisperSTT
from app.tts.piper_tts import PiperTTS


def build_pipeline(settings: Settings, *, session_id: str, language: str = "it"):
    """Crea i componenti e li collega nella pipeline Pipecat.

    Restituisce l'oggetto pipeline pronto per `run()` (da completare a runtime).
    """
    long_term = LongTermMemory(settings.long_term_db_path)
    short_term = ShortTermMemory(max_turns=settings.short_term_max_turns)

    from app.agent.prompts import load_system_prompt

    base_prompt = load_system_prompt(language, disable_thinking=settings.llm_disable_thinking)
    assembler = ContextAssembler(base_system_prompt=base_prompt, long_term=long_term)

    agent = build_agent(settings, language=language)
    stt = FasterWhisperSTT(
        model=settings.stt_model,
        device=settings.stt_device,
        compute_type=settings.stt_compute_type,
        language=None if settings.stt_language == "auto" else settings.stt_language,
    )
    tts = PiperTTS(
        voice_it=settings.tts_voice_it,
        voice_en=settings.tts_voice_en,
        default_lang=settings.tts_default_lang,
    )

    # TODO(runtime): costruire la Pipecat Pipeline con transport + VAD + stt + llm_service + tts.
    _ = (agent, stt, tts, assembler, short_term)
    raise NotImplementedError("Assemblare la Pipecat Pipeline (vedi docstring)")


def main() -> None:
    settings = Settings.from_env()
    build_pipeline(settings, session_id="demo")


if __name__ == "__main__":
    main()
