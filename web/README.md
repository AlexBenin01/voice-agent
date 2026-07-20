# web — Client browser

Client minimale per la demo: cattura del microfono e riproduzione audio. Si collega
all'orchestrator tramite il transport realtime di Pipecat (WebRTC/WebSocket).

Stato: **scaffolding**. `index.html` predispone l'accesso al microfono; l'integrazione col
transport va completata insieme a `orchestrator/app/transports/web.py`.

Per servirlo in locale durante lo sviluppo:

```bash
python -m http.server 5173 --directory web
```
