"""Tests for speech text normalization before TTS synthesis."""

from __future__ import annotations

from openjarvis.speech._text_normalize import normalize_for_speech


def test_plain_prose_is_unchanged():
    text = "Good evening, Boss. Swasti is ready. How can I help?"
    assert normalize_for_speech(text) == text


def test_markdown_formatting_and_links_are_cleaned():
    raw = (
        "### Quick Summary\n\n"
        "Here is **Swasti** with *natural* speech and `uv sync`.\n"
        "- Check [OpenJarvis docs](https://example.com/docs)\n"
        "- Visit https://example.com/raw for details\n"
    )
    cleaned = normalize_for_speech(raw)

    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "###" not in cleaned
    assert "https://" not in cleaned
    assert "Quick Summary." in cleaned
    assert "Here is Swasti with natural speech and uv sync." in cleaned
    assert "Check OpenJarvis docs." in cleaned


def test_fenced_code_blocks_become_spoken_cue():
    raw = "Run this:\n```python\nprint('hello')\n```\nThen restart."
    cleaned = normalize_for_speech(raw)

    assert "```" not in cleaned
    assert "print" not in cleaned
    assert "code snippet on screen" in cleaned
    assert "Then restart." in cleaned


def test_markdown_table_reads_cleanly():
    raw = "| Engine | Status |\n| --- | --- |\n| Ollama | Ready |"
    cleaned = normalize_for_speech(raw)

    assert "|" not in cleaned
    assert "---" not in cleaned
    assert "Engine, Status." in cleaned
    assert "Ollama, Ready" in cleaned
