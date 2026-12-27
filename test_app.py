from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import llm  # noqa: E402

APP = str(Path(__file__).parent / "app.py")


class DownClient:
    model = "down"
    calls = []

    def chat_json(self, *args, **kwargs):
        raise llm.LLMError("connection refused (test double)")


def run_app():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    return app


def markdown(app):
    return "\n".join(m.value for m in app.markdown)


def test_sample_produces_linked_key_points():
    app = run_app()
    app.selectbox[0].select("meeting_release_planning.srt")
    app.text_input[0].input("https://youtu.be/abcDEF_1234")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "https://www.youtube.com/watch?v=abcDEF_1234&t=" in markdown(app)


def test_pasted_markdown_is_escaped():
    app = run_app()
    app.text_area[0].input("0:01\n[click](http://evil.example) now\n0:05\nsecond line here")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "[click](http://evil.example)" not in markdown(app)
    assert "\\[click\\]" in markdown(app)


def test_bad_url_and_empty_input_are_reported():
    app = run_app()
    app.button[0].click().run()
    assert app.info
    app.text_area[0].input("Some text. More text.")
    app.text_input[0].input("https://example.com/video")
    app.button[0].click().run()
    assert "YouTube" in app.error[0].value


def test_llm_failure_still_shows_extracts():
    with patch.object(llm, "OllamaClient", DownClient):
        app = run_app()
        app.selectbox[0].select("youtube_paste_repotting.txt")
        app.checkbox[0].check()
        app.button[0].click().run()
    assert not app.exception
    assert "LLM summary unavailable" in app.error[0].value
    assert any("Key points" in h.value for h in app.header)
