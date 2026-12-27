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


def rendered_html(app):
    return "\n".join(e.proto.body for e in app.get("html"))


def test_sample_produces_linked_key_points():
    app = run_app()
    app.selectbox[0].select("meeting_release_planning.srt")
    app.text_input[0].input("https://youtu.be/abcDEF_1234")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "https://www.youtube.com/watch?v=abcDEF_1234&amp;t=" in rendered_html(app)


def test_hostile_text_never_reaches_markdown():
    # Caption tags are stripped by the parser; entities decode back to "<".
    hostile = ("&lt;img src=x onerror=alert(1)&gt; www.evil.example bob@evil.example "
               "[click](http://evil.example) :material/home:")
    app = run_app()
    app.text_area[0].input(f"0:01\n{hostile}\n0:05\nsecond line here")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "evil" not in markdown(app)
    body = rendered_html(app)
    assert "&lt;img src=x onerror=alert(1)&gt;" in body and "<img" not in body
    assert "<a " not in body


def test_parser_error_quoting_input_is_plain_text():
    app = run_app()
    app.text_area[0].input("1\n![x](http://evil.example/p.png) --> nope\ntext")
    app.button[0].click().run()
    assert not app.exception
    assert "evil" not in app.error[0].value
    assert any("evil.example" in e.value for e in app.text)


def test_bad_url_and_empty_input_are_reported():
    app = run_app()
    app.button[0].click().run()
    assert app.info
    app.text_area[0].input("Some text. More text.")
    app.text_input[0].input("https://example.com/video")
    app.button[0].click().run()
    assert any("YouTube" in e.value for e in app.text)


def test_llm_failure_still_shows_extracts():
    with patch.object(llm, "OllamaClient", DownClient):
        app = run_app()
        app.selectbox[0].select("youtube_paste_repotting.txt")
        app.checkbox[0].check()
        app.button[0].click().run()
    assert not app.exception
    assert "LLM summary unavailable" in app.error[0].value
    assert any("Key points" in h.value for h in app.header)
