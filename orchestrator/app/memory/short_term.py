"""Short Session: finestra scorrevole degli ultimi N turni (in RAM).

Prompt piccolo → TTFT basso e costante. Nessuna dipendenza esterna.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


class ShortTermMemory:
    """Mantiene solo gli ultimi `max_turns` turni della conversazione viva."""

    def __init__(self, max_turns: int = 12) -> None:
        if max_turns < 1:
            raise ValueError("max_turns deve essere >= 1")
        self.max_turns = max_turns
        self._turns: deque[Turn] = deque(maxlen=max_turns)

    def add(self, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError(f"role non valido: {role!r}")
        self._turns.append(Turn(role=role, content=content))

    def add_user(self, content: str) -> None:
        self.add("user", content)

    def add_assistant(self, content: str) -> None:
        self.add("assistant", content)

    def window(self) -> list[Turn]:
        """Turni correnti, dal più vecchio al più recente."""
        return list(self._turns)

    def to_messages(self) -> list[dict[str, str]]:
        """Formato messaggi OpenAI-compatible (senza il system prompt)."""
        return [{"role": t.role, "content": t.content} for t in self._turns]

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)
