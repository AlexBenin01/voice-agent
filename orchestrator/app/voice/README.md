# Layer voce (Pipecat) — MVP

Voice agent **browser <-> voce** completamente locale per audio, con l'LLM su Colab.

```
browser (mic/speaker) --WebRTC--> [ Silero VAD -> Whisper STT (CPU)
                                    -> LLM (vLLM) -> Kokoro TTS (CPU) ] --WebRTC--> browser
```

- **STT**: `WhisperSTTService` (faster-whisper, CPU) — modello `SMALL` (IT+EN).
- **TTS**: `KokoroTTSService` (ONNX, CPU) — self-contained, nessun server esterno.
- **LLM**: `OpenAILLMService` puntato al tuo vLLM (Increment 1). DataPizza + tool = Increment 2.
- **VAD / turn-taking / barge-in**: gestiti da Pipecat.

## Prerequisiti
- Endpoint vLLM attivo su Colab e `LLM_BASE_URL` nel `.env` (root del repo) — come per la chat.
- Python 3.11, venv attivo.

## Installazione (CPU)
```powershell
cd orchestrator
pip install -r requirements-voice.txt
# verifica che i pezzi importino (kokoro si importa come kokoro_onnx)
python -c "import pipecat, kokoro_onnx, pipecat_ai_prebuilt; from pipecat.services.whisper.stt import WhisperSTTService; print('pipecat OK')"
```

## Avvio
```powershell
cd orchestrator
python -m app.voice.bot
```
Il runner Pipecat stampa un URL (client WebRTC prebuilt): aprilo nel browser, consenti il
microfono e parla. L'agente si presenta e risponde a voce.

## Note
- Prima esecuzione: scarica i modelli Whisper (SMALL) e Kokoro -> attendi.
- Se `python -m app.voice.bot` non trova il client, prova `python app/voice/bot.py`.
- Latenza: su CPU lo STT aggiunge qualche centinaio di ms; per la voce va bene, e il TTFT
  dell'LLM resta quello misurato col probe. Ottimizzazioni (modello Whisper piu' piccolo,
  ecc.) dopo che il flusso funziona.
- Increment 2: sostituire `OpenAILLMService` con un LLMService custom che chiama il
  DataPizza Agent (tool + memoria short/long) — la "cucitura" LLM della pipeline.
