# VoiceAgent

Agente conversazionale **vocale full-duplex** in tempo reale, stile call center: ascolta, ragiona,
usa gli strumenti giusti e risponde con **voce naturale**, con latenza bassa e costante. Supporta
italiano e inglese, **barge-in** (interruzioni) e continuità tra le chiamate (memoria short + long
session).

Demo inclusa: **AgroVeneto**, il customer care di un'azienda agricola che vende e spedisce piante,
alberi da frutto, piante da bacche e prodotto fresco.

![Metriche di latenza end-to-end](assets/metrics.png)

## Cosa fa

- 🎙️ **STT** — trascrizione in tempo reale con Whisper large-v3 su GPU (fallback locale faster-whisper su CPU).
- 🧠 **LLM + tool** — Qwen3.6-35B-A3B servito con vLLM (endpoint OpenAI-compatible), orchestrato da un
  DataPizza Agent con memoria: chiama gli strumenti quando serve invece di inventare.
- 🔊 **TTS** — voce calda e naturale con XTTS-v2 su GPU (fallback locale Kokoro su CPU).
- 🔁 **Turn-taking** — endpointing semantico Smart-Turn v3 + VAD Silero + riduzione rumore RNNoise,
  con barge-in e un filtro anti-allucinazione sullo STT.
- 🧰 **Strumenti call center** — stato ordine, disponibilità e prezzo (catalogo CSV **aggiornabile a
  runtime**), preventivo di spedizione, consigli di coltivazione, FAQ ed escalation a operatore umano.

## Architettura

| Livello | Tecnologia | Ruolo |
|---|---|---|
| **Cervello** | [DataPizza AI](https://github.com/datapizza-labs/datapizza-ai) | Agent + tool + memoria, streaming token |
| **Voce realtime** | [Pipecat](https://github.com/pipecat-ai/pipecat) | VAD, Smart-Turn v3, barge-in, WebRTC, streaming STT↔TTS |
| **STT** | Whisper large-v3 | riconoscimento vocale su GPU (OpenAI-compatible) |
| **LLM** | [vLLM](https://github.com/vllm-project/vllm) · Qwen3.6-35B-A3B | ragionamento + tool-calling |
| **TTS** | XTTS-v2 | sintesi vocale, voce calda |

**Principio di latenza**: sul tunnel verso la GPU viaggia **solo testo**; l'audio è gestito ai bordi
dall'orchestrator → tempi morti bassi e costanti.

```
browser ──WebRTC──▶ Orchestrator (Pipecat)                          GPU (A100)
                    RNNoise → VAD → STT ─┐
                                         ├─ testo ─▶ vLLM (Qwen3.6) + DataPizza Agent (tool + memoria)
                    TTS ◀── token ───────┘
```

## Catalogo prodotti (editabile a runtime)

Disponibilità, prezzi, quantità, stagionalità e consigli di coltivazione stanno in
[`orchestrator/data/catalogo.csv`](orchestrator/data/catalogo.csv). I tool lo rileggono quando il file
cambia: aggiungere, rimuovere o aggiornare un articolo **non richiede riavvio**.

## Quickstart

I modelli speech + LLM girano su GPU (es. Colab A100), l'orchestrator gira in locale.

```bash
# 1) Servizi GPU: apri i notebook in llm_colab/ (vLLM per l'LLM, + STT/TTS su GPU),
#    avvia i tunnel e copia gli URL pubblici.

# 2) Configura l'orchestrator
cp .env.example .env        # imposta LLM_BASE_URL / STT_BASE_URL / XTTS_BASE_URL con i tunnel

# 3) Avvia l'agente vocale (dalla cartella orchestrator/)
cd orchestrator
pip install -r requirements-voice.txt
python -m app.voice.bot     # poi apri l'URL WebRTC che viene stampato
```

Solo cervello (chat testuale, senza layer voce):

```bash
cd orchestrator
python -m app.chat_cli --backend datapizza
```

## Struttura

- [`orchestrator/`](orchestrator/) — app Pipecat (realtime) + DataPizza Agent + memoria + tool + catalogo CSV
- [`llm_colab/`](llm_colab/) — notebook per servire LLM / STT / TTS su GPU
- [`web/`](web/) — client browser minimale (microfono/altoparlante)
- [`deploy/`](deploy/) — docker-compose ed esempio `.env`
- [`scripts/`](scripts/) — utility (es. sonda di latenza)

## Licenza

[GNU AGPL-3.0](LICENSE). Open source con **copyleft forte**: chiunque usi o modifichi il progetto —
**anche un'azienda, anche offrendolo come servizio di rete/cloud** — deve rendere disponibile il
codice sorgente completo con la stessa licenza. Non è consentito integrarlo in prodotti proprietari
chiusi; per usi diversi serve un accordo separato con l'autore.
