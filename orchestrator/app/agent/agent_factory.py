"""Costruzione del DataPizza Agent puntato al vLLM su Colab (OpenAI-compatible).

Import di datapizza isolati nella funzione: il package resta importabile senza la libreria.
"""

from __future__ import annotations

from typing import Any

from app.agent.prompts import load_system_prompt
from app.config import Settings


def build_agent(
    settings: Settings, *, language: str = "it", memory: Any = None, with_tools: bool = True
) -> Any:
    """Crea l'Agent. Sul tunnel verso Colab viaggia SOLO testo.

    Usa `OpenAILikeClient` (datapizza.clients.openai_like): è il client per endpoint
    OpenAI-compatible custom (vLLM/Ollama) e accetta `base_url`.

    Con `with_tools=False` l'Agent non riceve tool → non invia `tool_choice=auto`, quindi gira
    anche su un vLLM lanciato senza `--enable-auto-tool-choice` (utile per la sola conversazione).
    """
    from datapizza.agents import Agent
    from datapizza.clients.openai_like import OpenAILikeClient

    from app.agent.tools.call_center import CALL_CENTER_TOOLS

    client = OpenAILikeClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        # Temperatura bassa = function-calling piu' deterministico (meno "narrazione" al posto della
        # tool-call). ATTENZIONE: il client la applica solo se truthy -> NON usare 0.0 (verrebbe
        # ignorata e vLLM userebbe il suo default ~0.7). Tienila > 0 (es. 0.2) via LLM_TEMPERATURE.
        temperature=settings.llm_temperature,
    )
    system_prompt = load_system_prompt(language, disable_thinking=settings.llm_disable_thinking)

    kwargs: dict[str, Any] = {
        "name": "voiceagent",
        "system_prompt": system_prompt,
        "client": client,
        "tools": CALL_CENTER_TOOLS if with_tools else [],
        "max_steps": 4,      # contenuto: risposte rapide e mirate
        "stream": True,      # streaming dei token verso l'aggregatore di frasi → TTS
        "stateless": False,  # CRUCIALE: mantiene la memoria di conversazione tra i turni
    }
    if memory is not None:
        kwargs["memory"] = memory
    return Agent(**kwargs)
