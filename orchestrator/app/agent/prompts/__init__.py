"""Caricamento dei system prompt (IT/EN) per il VoiceAgent."""

from __future__ import annotations

from pathlib import Path

_PROMPT_DIR = Path(__file__).parent
_NO_THINK_HINT = (
    "\n\nRispondi sempre in modo diretto e conciso, senza ragionamento esplicito. /no_think"
)


def load_system_prompt(language: str = "it", *, disable_thinking: bool = True) -> str:
    """Restituisce il system prompt per la lingua data.

    Con `disable_thinking=True` aggiunge l'istruzione di non-thinking (bassa latenza).
    """
    filename = "system_en.txt" if language.lower().startswith("en") else "system_it.txt"
    text = (_PROMPT_DIR / filename).read_text(encoding="utf-8").strip()
    if disable_thinking:
        text += _NO_THINK_HINT
    return text
