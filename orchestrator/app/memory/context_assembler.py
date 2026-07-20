"""Context engineering: recupero long-term → merge short-term → contesto compatto.

Mantiene il contesto a dimensione limitata, così il prompt resta piccolo e il TTFT basso
e costante. Nessuna dipendenza esterna.
"""

from __future__ import annotations

from .long_term import LongTermMemory, SessionContext
from .short_term import ShortTermMemory


class ContextAssembler:
    """Costruisce system prompt e lista messaggi fondendo long-term e short-term."""

    def __init__(
        self,
        base_system_prompt: str,
        long_term: LongTermMemory | None = None,
        max_facts: int = 10,
    ) -> None:
        self.base_system_prompt = base_system_prompt.strip()
        self.long_term = long_term
        self.max_facts = max_facts

    def build_system_prompt(self, session_id: str) -> str:
        parts = [self.base_system_prompt]
        if self.long_term is not None:
            block = self._render_long_term(self.long_term.load(session_id))
            if block:
                parts.append(block)
        return "\n\n".join(p for p in parts if p)

    def _render_long_term(self, ctx: SessionContext) -> str:
        blocks: list[str] = []
        if ctx.summary:
            blocks.append(f"Riassunto delle interazioni precedenti:\n{ctx.summary}")
        if ctx.facts:
            facts = list(ctx.facts.items())[: self.max_facts]
            rendered = "\n".join(f"- {key}: {value}" for key, value in facts)
            blocks.append(f"Fatti noti sull'utente:\n{rendered}")
        return "\n\n".join(blocks)

    def build_messages(
        self,
        session_id: str,
        short_term: ShortTermMemory,
        user_input: str,
    ) -> list[dict[str, str]]:
        """Messaggi OpenAI-compatible: system (con long-term) + finestra short + input."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.build_system_prompt(session_id)}
        ]
        messages.extend(short_term.to_messages())
        messages.append({"role": "user", "content": user_input})
        return messages
