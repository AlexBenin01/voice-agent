"""Configurazione dell'orchestrator, caricata dall'ambiente (vedi .env.example).

Niente dipendenze pesanti: pure stdlib, così è testabile in CI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _get_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Impostazioni runtime. Usa `Settings.from_env()` per popolarle dall'ambiente."""

    # LLM (Colab A100 via vLLM, OpenAI-compatible) — SOLO TESTO sul tunnel
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "not-needed-for-vllm"
    llm_model: str = "Qwen/Qwen3-8B"
    llm_disable_thinking: bool = True
    llm_max_tokens: int = 256
    llm_temperature: float = 0.4
    # Cervello del path voce: "openai" (vLLM diretto) | "datapizza" (Agent + tool + memoria)
    agent_backend: str = "openai"
    # Tool call-center per il DataPizza Agent. Richiede vLLM con --enable-auto-tool-choice.
    # Default false: la conversazione gira anche su un vLLM senza i flag tool-calling.
    agent_tools: bool = False

    # STT — se stt_base_url e' valorizzato usa il Whisper REMOTO su GPU (OpenAI-compatible,
    # /v1/audio/transcriptions su Colab); altrimenti Whisper LOCALE (faster-whisper, CPU).
    stt_base_url: str = ""
    stt_model: str = "openai/whisper-large-v3"
    stt_device: str = "auto"
    stt_compute_type: str = "auto"
    stt_language: str = "auto"

    # TTS (locale, Piper)
    tts_voice_it: str = "it_IT-riccardo-x_low"
    tts_voice_en: str = "en_US-amy-medium"
    tts_default_lang: str = "it"

    # TTS su GPU (XTTS-v2 su Colab, voce calda). Se xtts_base_url e' valorizzato usa XTTS remoto
    # (contratto xtts-streaming-server: /studio_speakers + /tts_stream); altrimenti Kokoro locale (CPU).
    # xtts_base_url NON ha /v1 (l'XTTSService di Pipecat aggiunge /studio_speakers e /tts_stream).
    xtts_base_url: str = ""
    xtts_voice: str = "Sofia Hellen"

    # VAD / microfono / turn-taking — calibrazione sensibilità e robustezza al rumore.
    # I default coincidono con i default di Pipecat (nessun cambio di comportamento a parita'
    # di filtro): la calibrazione vera si fa tarando questi valori via env dopo aver misurato.
    # Range consigliati per ambiente rumoroso (call-center): confidence 0.6-0.7, min_volume
    # 0.5-0.6. Con SMART_TURN attivo tieni vad_stop_secs basso (0.2): l'endpointing lo decide
    # semanticamente lo Smart-Turn, non il timer di silenzio del VAD.
    vad_confidence: float = 0.7
    vad_start_secs: float = 0.2
    vad_stop_secs: float = 0.2
    vad_min_volume: float = 0.6
    # Filtro rumore a monte (prima di VAD/STT): "rnnoise" (open-source) | "off".
    # E' la leva pulita per "ignorare il rumore esterno": rimuove il rumore invece di alzare
    # ciecamente le soglie del VAD (che taglierebbero anche la voce debole del partecipante).
    noise_filter: str = "rnnoise"
    # Endpointing semantico Smart-Turn v3 (True, default Pipecat) o baseline VAD-only (False).
    # Il False serve solo per A/B: misura quanto Smart-Turn riduce i tagli sulle pause.
    smart_turn: bool = True

    # Memoria / contesto
    short_term_max_turns: int = 12
    long_term_db_path: str = "data/voiceagent.sqlite"
    context_summary_trigger_turns: int = 20

    # Server / trasporto
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm_base_url=_get("LLM_BASE_URL", cls.llm_base_url),
            llm_api_key=_get("LLM_API_KEY", cls.llm_api_key),
            llm_model=_get("LLM_MODEL", cls.llm_model),
            llm_disable_thinking=_get_bool("LLM_DISABLE_THINKING", cls.llm_disable_thinking),
            llm_max_tokens=_get_int("LLM_MAX_TOKENS", cls.llm_max_tokens),
            llm_temperature=_get_float("LLM_TEMPERATURE", cls.llm_temperature),
            agent_backend=_get("AGENT_BACKEND", cls.agent_backend),
            agent_tools=_get_bool("AGENT_TOOLS", cls.agent_tools),
            stt_base_url=_get("STT_BASE_URL", cls.stt_base_url),
            stt_model=_get("STT_MODEL", cls.stt_model),
            stt_device=_get("STT_DEVICE", cls.stt_device),
            stt_compute_type=_get("STT_COMPUTE_TYPE", cls.stt_compute_type),
            stt_language=_get("STT_LANGUAGE", cls.stt_language),
            tts_voice_it=_get("TTS_VOICE_IT", cls.tts_voice_it),
            tts_voice_en=_get("TTS_VOICE_EN", cls.tts_voice_en),
            tts_default_lang=_get("TTS_DEFAULT_LANG", cls.tts_default_lang),
            xtts_base_url=_get("XTTS_BASE_URL", cls.xtts_base_url),
            xtts_voice=_get("XTTS_VOICE", cls.xtts_voice),
            vad_confidence=_get_float("VAD_CONFIDENCE", cls.vad_confidence),
            vad_start_secs=_get_float("VAD_START_SECS", cls.vad_start_secs),
            vad_stop_secs=_get_float("VAD_STOP_SECS", cls.vad_stop_secs),
            vad_min_volume=_get_float("VAD_MIN_VOLUME", cls.vad_min_volume),
            noise_filter=_get("NOISE_FILTER", cls.noise_filter),
            smart_turn=_get_bool("SMART_TURN", cls.smart_turn),
            short_term_max_turns=_get_int("SHORT_TERM_MAX_TURNS", cls.short_term_max_turns),
            long_term_db_path=_get("LONG_TERM_DB_PATH", cls.long_term_db_path),
            context_summary_trigger_turns=_get_int(
                "CONTEXT_SUMMARY_TRIGGER_TURNS", cls.context_summary_trigger_turns
            ),
            host=_get("HOST", cls.host),
            port=_get_int("PORT", cls.port),
            log_level=_get("LOG_LEVEL", cls.log_level),
        )
