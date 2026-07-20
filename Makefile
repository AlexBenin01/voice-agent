.PHONY: install lint format test chat chat-datapizza run probe

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check .

format:
	ruff format .

test:
	pytest

# Chat testuale con l'agente (backend direct: serve solo l'endpoint Colab attivo)
chat:
	cd orchestrator && python -m app.chat_cli

# Chat con il vero DataPizza Agent + tool (richiede: pip install datapizza-ai datapizza-ai-clients-openai-like)
chat-datapizza:
	cd orchestrator && python -m app.chat_cli --backend datapizza

# Avvia l'orchestrator voce (richiede orchestrator/ deps + .env con LLM_BASE_URL)
run:
	cd orchestrator && python -m app.main

# Misura TTFT contro l'endpoint vLLM definito in .env
probe:
	python scripts/latency_probe.py
