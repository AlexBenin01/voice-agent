"""Test dei moduli di memoria: short-term, long-term, summarizer."""

from __future__ import annotations

import pytest

from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory
from app.memory.summarizer import NaiveSummarizer


def test_short_term_rolling_window_drops_oldest():
    mem = ShortTermMemory(max_turns=2)
    mem.add_user("ciao")
    mem.add_assistant("salve")
    mem.add_user("vorrei info")  # spinge fuori il più vecchio
    msgs = mem.to_messages()
    assert len(msgs) == 2
    assert msgs[0] == {"role": "assistant", "content": "salve"}
    assert msgs[1] == {"role": "user", "content": "vorrei info"}


def test_short_term_rejects_invalid_role():
    mem = ShortTermMemory()
    with pytest.raises(ValueError):
        mem.add("system", "no")


def test_short_term_requires_positive_window():
    with pytest.raises(ValueError):
        ShortTermMemory(max_turns=0)


def test_long_term_summary_and_facts_roundtrip():
    mem = LongTermMemory(":memory:")
    sid = "caller-42"
    mem.save_summary(sid, "Cliente premium, problema fatturazione.")
    mem.upsert_fact(sid, "nome", "Mario")
    mem.upsert_fact(sid, "piano", "premium")
    mem.upsert_fact(sid, "piano", "business")  # upsert sovrascrive

    ctx = mem.load(sid)
    assert ctx.summary == "Cliente premium, problema fatturazione."
    assert ctx.facts == {"nome": "Mario", "piano": "business"}
    mem.close()


def test_long_term_unknown_session_is_empty():
    mem = LongTermMemory(":memory:")
    ctx = mem.load("nope")
    assert ctx.summary == ""
    assert ctx.facts == {}
    mem.close()


def test_long_term_persists_to_file(tmp_path):
    db = tmp_path / "nested" / "voiceagent.sqlite"
    mem = LongTermMemory(str(db))
    mem.save_summary("s1", "riassunto")
    mem.close()

    reopened = LongTermMemory(str(db))
    assert reopened.get_summary("s1") == "riassunto"
    reopened.close()


def test_naive_summarizer_truncates():
    from app.memory.short_term import Turn

    summarizer = NaiveSummarizer(max_chars=20)
    turns = [Turn("user", "x" * 50)]
    out = summarizer.summarize(turns, previous_summary="prev")
    assert len(out) <= 20
    assert out.endswith("…")
