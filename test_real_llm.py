"""Real local model check. Skipped when Ollama or the model is unavailable."""
import json
import os
from pathlib import Path
import urllib.request

import pytest

import analysis
import llm
import summarizer as s


def model_available():
    client = llm.OllamaClient()
    try:
        with urllib.request.urlopen(f"{client.url}/api/tags", timeout=2) as reply:
            names = [m["name"] for m in json.load(reply)["models"]]
    except (OSError, ValueError, KeyError):
        return False
    return client.model in names


@pytest.mark.skipif(not model_available(), reason="Ollama model not available")
def test_real_model_returns_only_source_timestamps(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_EVENTS_PATH", os.fspath(tmp_path / "events.jsonl"))
    cues = s.load_transcript(Path(__file__).parent / "samples" / "meeting_release_planning.srt")
    report = analysis.analyze_llm(cues, llm.OllamaClient(), limit=5)
    starts = {s.stamp(c.start_ms) for c in cues}
    assert report["summary"] and 1 <= len(report["key_points"]) <= 5
    assert all(p["start"] in starts for p in report["key_points"])
