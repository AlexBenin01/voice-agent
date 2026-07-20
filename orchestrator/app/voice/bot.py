"""Voice agent MVP (Pipecat) — Increment 1.

Catena: browser (SmallWebRTC) -> Silero VAD -> Whisper STT (CPU) -> LLM (vLLM) ->
Kokoro TTS (CPU) -> browser. Turn-taking e barge-in li gestisce Pipecat.

Increment 1: l'LLM e' l'`OpenAILLMService` di Pipecat puntato al TUO endpoint vLLM
(OpenAI-compatible). Il DataPizza Agent con i tool arriva nell'Increment 2 come
LLMService custom (vedi docs/architecture.md, la "cucitura" del cervello).

Prerequisiti: endpoint vLLM attivo su Colab + LLM_BASE_URL nel .env (root del repo).
Avvio (dalla cartella orchestrator/):  python -m app.voice.bot
Poi apri nel browser l'URL che stampa il runner (client WebRTC prebuilt).

Basato sull'esempio ufficiale Pipecat examples/getting-started/06a-voice-agent-local
e examples/voice/voice-kokoro (API Pipecat v1.4).
"""

from __future__ import annotations

import aiohttp
from loguru import logger

from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.observers.loggers.metrics_log_observer import MetricsLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.whisper.stt import Model, WhisperSTTService
from pipecat.services.xtts.tts import XTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_stop import (
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.agent.prompts import load_system_prompt
from app.config import Settings
from app.voice.transcript_filter import TranscriptFilter

# Il runner sceglie il transport in base agli args; per il browser locale usiamo "webrtc".
# `audio_in_filter` applica la soppressione rumore A MONTE (prima di VAD/STT): e' il modo
# pulito per ignorare il rumore esterno senza alzare ciecamente le soglie del VAD.
def _make_audio_in_filter(settings: Settings):
    """Filtro rumore a monte (RNNoise), con fallback pulito se pyrnnoise non e' installato."""
    if settings.noise_filter.lower() != "rnnoise":
        return None
    import importlib.util

    if importlib.util.find_spec("pyrnnoise") is None:
        logger.warning(
            "NOISE_FILTER=rnnoise ma 'pyrnnoise' non e' installato: procedo SENZA filtro rumore. "
            'Installa con:  pip install "pipecat-ai[rnnoise]"  (oppure NOISE_FILTER=off per silenziare).'
        )
        return None
    logger.info("Filtro rumore a monte: RNNoise (open-source) attivo su audio_in")
    return RNNoiseFilter()


def _build_transport_params(settings: Settings) -> dict:
    def _webrtc() -> TransportParams:
        return TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_filter=_make_audio_in_filter(settings),
        )

    return {"webrtc": _webrtc}

_LANG = {"it": Language.IT, "en": Language.EN}
# Voci Kokoro per lingua (v1.0): IT femminile / EN femminile.
_KOKORO_VOICE = {Language.IT: "if_sara", Language.EN: "af_heart"}


_STT_PROMPT_IT = (
    "Assistenza clienti / call center in italiano: ordini, fatture, spedizioni, "
    "rimborsi, reclami, appuntamenti."
)


def _language(settings: Settings) -> Language:
    """Lingua forzata per STT/TTS. Su CPU l'auto-detect di Whisper e' inaffidabile:
    usiamo STT_LANGUAGE se impostata, altrimenti la lingua di default della conversazione.
    """
    code = settings.stt_language if settings.stt_language != "auto" else settings.tts_default_lang
    return _LANG.get(code.lower(), Language.IT)


def _build_stt(settings: Settings, lang: Language):
    """STT REMOTO su GPU (Whisper large-v3 OpenAI-compatible) se STT_BASE_URL e' valorizzato,
    altrimenti STT LOCALE su CPU (faster-whisper BASE + int8)."""
    if settings.stt_base_url:
        logger.info(f"STT remoto -> {settings.stt_model} @ {settings.stt_base_url}")
        prompt = _STT_PROMPT_IT if lang == Language.IT else None
        return OpenAISTTService(
            api_key=settings.llm_api_key,
            base_url=settings.stt_base_url,
            settings=OpenAISTTService.Settings(
                model=settings.stt_model, language=lang, prompt=prompt
            ),
        )
    logger.info("STT locale (faster-whisper BASE + int8, CPU)")
    return WhisperSTTService(
        settings=WhisperSTTService.Settings(model=Model.BASE, language=lang),
        device="cpu",
        compute_type="int8",
    )


def _build_tts(settings: Settings, lang: Language, aiohttp_session: aiohttp.ClientSession | None):
    """TTS: XTTS-v2 REMOTO su GPU (voce calda, voice-cloning) se XTTS_BASE_URL e' valorizzato,
    altrimenti Kokoro LOCALE su CPU (self-contained, ma piu' robotico)."""
    if settings.xtts_base_url and aiohttp_session is not None:
        logger.info(f"TTS remoto XTTS-v2 -> voce '{settings.xtts_voice}' @ {settings.xtts_base_url}")
        return XTTSService(
            base_url=settings.xtts_base_url,
            aiohttp_session=aiohttp_session,
            settings=XTTSService.Settings(voice=settings.xtts_voice, language=lang),
        )
    logger.info(f"TTS locale Kokoro (CPU), voce {_KOKORO_VOICE[lang]}")
    return KokoroTTSService(
        settings=KokoroTTSService.Settings(voice=_KOKORO_VOICE[lang], language=lang),
    )


def _build_vad(settings: Settings) -> SileroVADAnalyzer:
    """Silero VAD calibrato dai settings (sensibilità microfono + tempi di turno)."""
    params = VADParams(
        confidence=settings.vad_confidence,
        start_secs=settings.vad_start_secs,
        stop_secs=settings.vad_stop_secs,
        min_volume=settings.vad_min_volume,
    )
    logger.info(
        f"VAD calibrato: confidence={params.confidence} start={params.start_secs}s "
        f"stop={params.stop_secs}s min_volume={params.min_volume} "
        f"noise_filter={settings.noise_filter}"
    )
    return SileroVADAnalyzer(params=params)


def _build_turn_strategies(settings: Settings) -> UserTurnStrategies:
    """Strategia di fine-turno: Smart-Turn v3 (endpointing semantico) o baseline VAD-only.

    NB: la stop-strategy di default di Pipecat 1.4 e' GIA' Smart-Turn v3; qui la rendiamo
    esplicita e togglabile via SMART_TURN per poter fare A/B contro il baseline a solo silenzio.
    """
    if settings.smart_turn:
        logger.info("Turn-taking: Smart-Turn v3 (endpointing semantico, ~65 ms)")
        stop = [TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
    else:
        logger.info("Turn-taking: baseline VAD-only (SpeechTimeout) — solo per A/B")
        stop = [SpeechTimeoutUserTurnStopStrategy()]
    return UserTurnStrategies(stop=stop)


def _build_llm(settings: Settings, language: str, system_prompt: str):
    """Cervello del path voce: DataPizza Agent (tool+memoria) o OpenAILLMService (vLLM diretto).

    Selezione via AGENT_BACKEND ("datapizza" | "openai").
    """
    if settings.agent_backend.lower() == "datapizza":
        from app.agent.agent_factory import build_agent
        from app.agent.llm_service import DataPizzaLLMService

        memory = None
        try:
            from datapizza.memory import Memory

            memory = Memory()
        except Exception as exc:  # noqa: BLE001 (memoria opzionale)
            logger.warning(f"DataPizza Memory non disponibile ({exc}); procedo senza.")
        agent = build_agent(
            settings, language=language, memory=memory, with_tools=settings.agent_tools
        )
        tools_state = "con tool" if settings.agent_tools else "senza tool"
        logger.info(f"Cervello voce: DataPizza Agent ({tools_state} + memoria)")
        return DataPizzaLLMService(agent, disable_thinking=settings.llm_disable_thinking)

    logger.info("Cervello voce: OpenAILLMService -> vLLM")
    # enable_thinking=false -> Qwen3 non emette <think> (TTFT piu' basso + niente tag nel TTS).
    extra: dict = {}
    if settings.llm_disable_thinking:
        extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    return OpenAILLMService(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        settings=OpenAILLMService.Settings(
            model=settings.llm_model,
            system_instruction=system_prompt,
            extra=extra,
        ),
    )


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    settings = Settings.from_env()
    lang = _language(settings)
    lang_code = "en" if lang == Language.EN else "it"
    system_prompt = load_system_prompt(lang_code, disable_thinking=settings.llm_disable_thinking)
    logger.info(f"Voice bot -> {settings.llm_model} @ {settings.llm_base_url} (lingua {lang_code})")

    # STT: remoto su GPU (large-v3) se configurato, altrimenti locale su CPU.
    stt = _build_stt(settings, lang)

    # TTS: XTTS-v2 su GPU (voce calda) se XTTS_BASE_URL e' valorizzato, altrimenti Kokoro locale.
    # XTTSService richiede una ClientSession aiohttp: la creo solo quando serve e la chiudo in fondo.
    tts_session = aiohttp.ClientSession() if settings.xtts_base_url else None
    tts = _build_tts(settings, lang, tts_session)

    # Cervello: DataPizza Agent (tool+memoria) o vLLM diretto, via AGENT_BACKEND.
    llm = _build_llm(settings, lang_code, system_prompt)

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=_build_vad(settings),
            user_turn_strategies=_build_turn_strategies(settings),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            TranscriptFilter(),  # scarta le allucinazioni di Whisper (silenzio/rumore) prima del modello
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    # MetricsLogObserver logga (a livello DEBUG) il TTFB per ogni servizio (STT/LLM/TTS) e le
    # metriche di turno dello Smart-Turn: imposta LOG_LEVEL=DEBUG per vedere la latenza per stadio
    # e ricostruire la TTFA end-to-end. Vedi docs/latency-budget.md.
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=[MetricsLogObserver()],
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connesso")
        context.add_message(
            {"role": "developer", "content": "Presentati brevemente all'utente, in italiano."}
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnesso")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        if tts_session is not None:
            await tts_session.close()


async def bot(runner_args: RunnerArguments) -> None:
    """Entry point compatibile col runner Pipecat."""
    settings = Settings.from_env()
    transport = await create_transport(runner_args, _build_transport_params(settings))
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
