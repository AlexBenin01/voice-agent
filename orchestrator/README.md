# Orchestrator

Cuore realtime del VoiceAgent: pipeline **Pipecat** + cervello **DataPizza**.
Tiene l'audio (STT/TTS) in locale; sul tunnel verso Colab viaggia **solo testo**.

## Layout

```
app/
├── main.py            # assembla la pipeline Pipecat (entrypoint voce)
├── chat_cli.py        # CLI di test testuale (parla con l'agente senza il layer voce)
├── config.py          # Settings da ambiente (.env)
├── transports/        # web (ora) + telephony (estensione futura)
├── stt/               # cucitura STTService + FasterWhisperSTT (locale)
├── tts/               # cucitura TTSService + PiperTTS (locale)
├── agent/             # DataPizza: agent_factory, llm_service, tools/, prompts/
└── memory/            # short_term (rolling) + long_term (sqlite) + context_assembler
tests/                 # test dei moduli core (senza dipendenze pesanti)
```

## Cuciture intercambiabili

`STTService`, `TTSService` e l'adapter `DataPizzaLLMService` sono interfacce stabili:
cambiare modello/provider = nuova implementazione, **non** un rewrite della pipeline
(vedi [ADR 0004](../docs/adr/0004-gpu-speech-upgrade-trigger.md)).

## Sviluppo

```bash
# Dalla root del repo: lint + test dei moduli core (no GPU, no modelli)
ruff check .
pytest

# Runtime completo (richiede le dipendenze di questo pyproject + .env con LLM_BASE_URL)
python -m pip install -e .
python -m app.main
```

> I moduli `config`, `memory/*` e `context_assembler` sono già funzionanti e coperti da
> test. Gli stub STT/TTS/LLM/transport/main vanno completati con la logica runtime.
