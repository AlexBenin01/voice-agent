"""Riassunto della conversazione per la Long Session (gira fuori dall'hot path).

`Summarizer` è l'interfaccia; `NaiveSummarizer` è un placeholder no-LLM (concatena/tronca),
utile per i test e sostituibile con un summarizer basato su LLM.
"""

from __future__ import annotations

from typing import Protocol

from .short_term import Turn


class Summarizer(Protocol):
    def summarize(self, turns: list[Turn], previous_summary: str = "") -> str: ...


class NaiveSummarizer:
    """Placeholder: unisce il riassunto precedente con i turni recenti e tronca."""

    def __init__(self, max_chars: int = 600) -> None:
        self.max_chars = max_chars

    def summarize(self, turns: list[Turn], previous_summary: str = "") -> str:
        parts = [previous_summary.strip()] if previous_summary.strip() else []
        parts.extend(f"{t.role}: {t.content}" for t in turns)
        text = " ".join(parts).strip()
        if len(text) > self.max_chars:
            text = text[: self.max_chars - 1].rstrip() + "…"
        return text
