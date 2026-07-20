"""Test di Settings (parsing ambiente) e del caricamento dei system prompt."""

from __future__ import annotations

from app.agent.prompts import load_system_prompt
from app.config import Settings


def test_settings_defaults():
    s = Settings.from_env()
    assert s.llm_model  # presente
    assert s.short_term_max_turns >= 1


def test_settings_reads_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen3-4B")
    monkeypatch.setenv("LLM_DISABLE_THINKING", "false")
    monkeypatch.setenv("SHORT_TERM_MAX_TURNS", "7")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.1")
    s = Settings.from_env()
    assert s.llm_model == "Qwen/Qwen3-4B"
    assert s.llm_disable_thinking is False
    assert s.short_term_max_turns == 7
    assert s.llm_temperature == 0.1


def test_settings_invalid_int_falls_back(monkeypatch):
    monkeypatch.setenv("SHORT_TERM_MAX_TURNS", "abc")
    s = Settings.from_env()
    assert s.short_term_max_turns == Settings.short_term_max_turns


def test_load_system_prompt_it_has_no_think_hint():
    prompt = load_system_prompt("it", disable_thinking=True)
    assert "/no_think" in prompt
    assert "call center" in prompt.lower()


def test_load_system_prompt_en_without_hint():
    prompt = load_system_prompt("en", disable_thinking=False)
    assert "/no_think" not in prompt
    assert "call center" in prompt.lower()
