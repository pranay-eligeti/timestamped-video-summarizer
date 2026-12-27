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


@pytest.mark.skipif(not model_available(), reason="Ollama model not available")
def test_real_model_through_the_ui(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LLM_EVENTS_PATH", os.fspath(tmp_path / "events.jsonl"))
    app = AppTest.from_file(str(Path(__file__).parent / "app.py"), default_timeout=600)
    app.run()
    app.selectbox[0].select("youtube_paste_repotting.txt")
    app.checkbox[0].check()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("LLM summary" in h.value for h in app.header)
