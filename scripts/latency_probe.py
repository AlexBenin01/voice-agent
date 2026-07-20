"""Misura il TTFT (time-to-first-token) contro l'endpoint vLLM (OpenAI-compatible).

Solo stdlib: legge la config da ambiente/.env, invia N richieste in streaming e riporta
p50/p95 del tempo al primo token. Vedi docs/latency-budget.md.

Uso:
    LLM_BASE_URL=https://xxxx.trycloudflare.com/v1 python scripts/latency_probe.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    """Carica un .env minimale nell'ambiente (senza dipendenze)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return ordered[idx]


def measure_ttft(base_url: str, api_key: str, model: str, prompt: str) -> float:
    """Ritorna il tempo (s) dal POST al primo token ricevuto in streaming."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": 64,
        "temperature": 0.4,
    }
    # Misura il TTFT nella stessa modalita' usata a runtime (non-thinking) se richiesto.
    if os.environ.get("LLM_DISABLE_THINKING", "true").strip().lower() in {"1", "true", "yes", "on"}:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (endpoint fidato)
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if line.startswith("data:") and line != "data: [DONE]":
                chunk = json.loads(line[len("data:") :].strip())
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if delta.get("content"):
                    return time.perf_counter() - start
    return time.perf_counter() - start


def main() -> None:
    # Console Windows: forza UTF-8 per evitare UnicodeEncodeError.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")

    _load_dotenv()
    base_url = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
    api_key = os.environ.get("LLM_API_KEY", "not-needed-for-vllm")
    model = os.environ.get("LLM_MODEL", "Qwen/Qwen3-8B")
    runs = int(os.environ.get("PROBE_RUNS", "10"))
    prompt = "Rispondi in una frase: qual e' l'orario di apertura?"

    print(f"Probe TTFT -> {base_url}  (model={model}, runs={runs})")
    samples: list[float] = []
    for i in range(runs):
        try:
            ttft = measure_ttft(base_url, api_key, model, prompt)
            samples.append(ttft)
            print(f"  run {i + 1:>2}: TTFT = {ttft * 1000:7.1f} ms")
        except Exception as exc:  # noqa: BLE001 (probe: vogliamo proseguire)
            print(f"  run {i + 1:>2}: errore: {exc}")

    if samples:
        print(
            f"\nTTFT  p50 = {_percentile(samples, 50) * 1000:.1f} ms   "
            f"p95 = {_percentile(samples, 95) * 1000:.1f} ms   "
            f"(n={len(samples)})"
        )
        print("Target di riferimento: p50 < 300 ms (vedi docs/latency-budget.md)")
    else:
        print("\nNessun campione: verifica LLM_BASE_URL e che vLLM sia attivo.")


if __name__ == "__main__":
    main()
