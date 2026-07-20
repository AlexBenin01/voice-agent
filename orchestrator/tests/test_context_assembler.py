"""Test del context assembler: merge long-term + short-term in un contesto compatto."""

from __future__ import annotations

from app.memory.context_assembler import ContextAssembler
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory


def test_system_prompt_without_long_term_is_base_only():
    assembler = ContextAssembler(base_system_prompt="Sei un assistente.")
    assert assembler.build_system_prompt("any") == "Sei un assistente."


def test_system_prompt_includes_summary_and_facts():
    lt = LongTermMemory(":memory:")
    lt.save_summary("s1", "Chiamata precedente su rimborso.")
    lt.upsert_fact("s1", "nome", "Anna")
    assembler = ContextAssembler(base_system_prompt="Base.", long_term=lt)

    prompt = assembler.build_system_prompt("s1")
    assert "Base." in prompt
    assert "Chiamata precedente su rimborso." in prompt
    assert "nome: Anna" in prompt
    lt.close()


def test_build_messages_order_system_window_input():
    lt = LongTermMemory(":memory:")
    lt.save_summary("s1", "Sintesi.")
    assembler = ContextAssembler(base_system_prompt="Base.", long_term=lt)

    short = ShortTermMemory(max_turns=4)
    short.add_user("prima")
    short.add_assistant("ok")

    messages = assembler.build_messages("s1", short, "domanda nuova")
    assert messages[0]["role"] == "system"
    assert "Sintesi." in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "prima"}
    assert messages[2] == {"role": "assistant", "content": "ok"}
    assert messages[-1] == {"role": "user", "content": "domanda nuova"}
    lt.close()


def test_max_facts_caps_rendered_facts():
    lt = LongTermMemory(":memory:")
    for i in range(5):
        lt.upsert_fact("s1", f"k{i}", f"v{i}")
    assembler = ContextAssembler(base_system_prompt="Base.", long_term=lt, max_facts=2)

    prompt = assembler.build_system_prompt("s1")
    rendered_facts = [line for line in prompt.splitlines() if line.startswith("- ")]
    assert len(rendered_facts) == 2
    lt.close()
