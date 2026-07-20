"""CLI di test del VoiceAgent (solo testo): parla con l'agente dal terminale.

Serve per provare il cervello (prompt + memoria + streaming + TTFT) senza il layer voce.

Due backend:
  - direct  (default): chiama l'endpoint vLLM (OpenAI-compatible) via stdlib, con system
            prompt + memoria short/long + context assembler. NESSUNA dipendenza extra:
            serve solo l'endpoint Colab attivo (LLM_BASE_URL nel .env).
  - datapizza: usa il vero DataPizza Agent con i tool. Richiede:
            pip install datapizza-ai datapizza-ai-clients-openai-like

Uso (dalla cartella orchestrator/):
    python -m app.chat_cli                      # backend direct
    python -m app.chat_cli --backend datapizza  # agente DataPizza + tool
    python -m app.chat_cli --lang en

Comandi durante la chat:  /reset  /facts  /remember chiave=valore  /summary  /help  /quit
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from app.agent.prompts import load_system_prompt
from app.config import Settings
from app.memory.context_assembler import ContextAssembler
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory
from app.memory.summarizer import NaiveSummarizer

SESSION_ID = "cli-demo"
HELP = (
    "Comandi: /reset (azzera conversazione)  /facts (mostra memoria lunga)  "
    "/remember k=v (salva un fatto)  /summary (riassumi nella memoria lunga)  "
    "/help  /quit"
)


def _load_dotenv(path: str = ".env") -> None:
    """Carica un .env minimale nell'ambiente (stdlib, niente dipendenze)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.split("#", 1)[0].strip())


def _check_endpoint(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=8) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _stream_vllm(settings: Settings, messages: list[dict[str, str]]):
    """Yield (delta_text, ttft|None). Il primo delta porta il TTFT in secondi."""
    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": True,
        "max_tokens": settings.llm_max_tokens,
        "temperature": settings.llm_temperature,
    }
    if settings.llm_disable_thinking:
        # Switch ufficiale Qwen3 lato vLLM: niente blocchi <think> -> TTFT piu' basso.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{settings.llm_base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.llm_api_key}",
        },
        method="POST",
    )
    start = time.perf_counter()
    first = True
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[len("data:") :].strip())
            delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
            if delta:
                yield delta, (time.perf_counter() - start if first else None)
                first = False


def run_direct(settings: Settings, language: str) -> None:
    long_term = LongTermMemory(settings.long_term_db_path)
    short = ShortTermMemory(max_turns=settings.short_term_max_turns)
    base_prompt = load_system_prompt(language, disable_thinking=settings.llm_disable_thinking)
    assembler = ContextAssembler(base_prompt, long_term=long_term)
    summarizer = NaiveSummarizer()

    print(f"VoiceAgent CLI (direct) -> {settings.llm_base_url}  [model={settings.llm_model}]")
    print(HELP + "\n")

    while True:
        try:
            user = input("Tu> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in {"/quit", "/exit"}:
            break
        if user == "/help":
            print(HELP)
            continue
        if user == "/reset":
            short.clear()
            print("(conversazione azzerata)")
            continue
        if user == "/facts":
            ctx = long_term.load(SESSION_ID)
            print(f"summary: {ctx.summary or '(vuoto)'}")
            print(f"facts: {ctx.facts or '(nessuno)'}")
            continue
        if user.startswith("/remember "):
            kv = user[len("/remember ") :]
            if "=" in kv:
                key, value = kv.split("=", 1)
                long_term.upsert_fact(SESSION_ID, key.strip(), value.strip())
                print(f"(memorizzato {key.strip()} = {value.strip()})")
            else:
                print("Uso: /remember chiave=valore")
            continue
        if user == "/summary":
            summary = summarizer.summarize(short.window(), long_term.get_summary(SESSION_ID))
            long_term.save_summary(SESSION_ID, summary)
            print(f"(riassunto salvato: {summary[:80]}...)")
            continue

        messages = assembler.build_messages(SESSION_ID, short, user)
        print("Agente> ", end="", flush=True)
        chunks: list[str] = []
        ttft: float | None = None
        try:
            for delta, t in _stream_vllm(settings, messages):
                if t is not None:
                    ttft = t
                print(delta, end="", flush=True)
                chunks.append(delta)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"\n[errore di connessione all'LLM: {exc}]")
            continue
        print()
        answer = "".join(chunks)
        short.add_user(user)
        short.add_assistant(answer)
        if ttft is not None:
            print(f"   (TTFT {ttft * 1000:.0f} ms)\n")

    long_term.close()
    print("Ciao!")


def run_datapizza(settings: Settings, language: str) -> None:
    from app.agent.agent_factory import build_agent

    memory = None
    try:
        from datapizza.memory import Memory

        memory = Memory()
    except Exception:  # noqa: BLE001 (memoria opzionale: continuiamo senza)
        pass

    agent = build_agent(settings, language=language, memory=memory)
    print(f"VoiceAgent CLI (datapizza) -> {settings.llm_base_url}  [model={settings.llm_model}]")
    print(HELP + "\n")

    while True:
        try:
            user = input("Tu> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in {"/quit", "/exit"}:
            break
        if user == "/help":
            print(HELP)
            continue

        print("Agente> ", end="", flush=True)
        try:
            streamed = False
            for item in agent.stream_invoke(user):
                delta = getattr(item, "delta", None)
                if delta:
                    streamed = True
                    print(delta, end="", flush=True)
            print()
            if not streamed:
                result = agent.run(user)
                print(getattr(result, "text", result))
        except Exception as exc:  # noqa: BLE001 (mostra l'errore reale per debug)
            print(f"\n[errore agente: {exc}]")
    print("Ciao!")


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI di test del VoiceAgent (testo)")
    parser.add_argument("--backend", choices=["direct", "datapizza"], default="direct")
    parser.add_argument("--lang", default=None, help="it|en (default: TTS_DEFAULT_LANG)")
    args = parser.parse_args()

    # Console Windows: forza UTF-8 per evitare UnicodeEncodeError sull'output del modello.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")

    # Cerca il .env nella cwd e nella root del repo (orchestrator/..).
    _load_dotenv(".env")
    _load_dotenv(str(Path(__file__).resolve().parents[2] / ".env"))

    settings = Settings.from_env()
    language = args.lang or settings.tts_default_lang

    if not _check_endpoint(settings.llm_base_url):
        print(f"Endpoint LLM non raggiungibile: {settings.llm_base_url}")
        print("Avvia llm_colab/serve_vllm.ipynb e imposta LLM_BASE_URL nel .env.")
        print("(vedi docs/runbook-colab.md)")
        return

    if args.backend == "datapizza":
        run_datapizza(settings, language)
    else:
        run_direct(settings, language)


if __name__ == "__main__":
    main()
