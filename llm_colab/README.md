# llm_colab — Serving su Colab A100

Notebook per servire i modelli su Colab Pro con A100. Procedura completa in
[../docs/runbook-colab.md](../docs/runbook-colab.md).

| Notebook | Cosa fa | Quando usarlo |
|---|---|---|
| `serve_vllm.ipynb` | Serve **Qwen3-8B** con vLLM (OpenAI-compatible) + tunnel | **Sempre** — è l'LLM del VoiceAgent |
| `serve_stt.ipynb` | Server STT (faster-whisper) su GPU + tunnel | **Opzionale** — solo per spostare lo STT su GPU |

## Principio

Sul tunnel verso Colab viaggia **solo testo** (default): l'audio (STT/TTS) resta
sull'orchestrator → latenza costante. `serve_stt.ipynb` rompe volutamente questo principio
(audio sul tunnel) ed è un'opzione, non il default — vedi
[ADR 0004](../docs/adr/0004-gpu-speech-upgrade-trigger.md).

## Output

Il notebook stampa l'URL pubblico del tunnel. Copialo nel `.env` dell'orchestrator:

```
LLM_BASE_URL=https://xxxx.trycloudflare.com/v1
```
