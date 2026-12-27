import io
import json
import urllib.error
from unittest.mock import patch

import pytest

import analysis
import llm
import summarizer as s


@pytest.fixture(autouse=True)
def events(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    monkeypatch.setenv("LLM_EVENTS_PATH", str(path))
    return path


class ScriptedClient:
    """Test double: answers map and reduce requests without any model."""
    model = "scripted-test-double"

    def __init__(self, map_replies, reduce_reply):
        self.map_replies, self.reduce_reply = list(map_replies), reduce_reply
        self.prompts, self.calls = [], []

    def chat_json(self, system, user, schema, num_predict=900):
        self.prompts.append(user)
        self.calls.append({"latency_ms": 1.0, "input_tokens": 10, "output_tokens": 5})
        if "selected_ids" in schema["properties"]:
            return self.reduce_reply
        return self.map_replies.pop(0)


def cues():
    return [s.Cue("Caching price caused stale prices.", 65000, 70000),
            s.Cue("An index fixed the discount query.", 3600000, 3605000),
            s.Cue("We moved the preview to a queue.", 3700000, 3705000)]


REDUCE = {"selected_ids": [2, 1, 2, 99], "summary": "Two fixes.", "topics": ["caching"]}


def test_marker_normalisation():
    assert llm.canonical_marker("[01:05]") == llm.canonical_marker("0:01:05") == 65
    assert llm.canonical_marker("#4") == "#4"
    assert llm.canonical_marker("about one minute") is None
    assert llm.canonical_marker("01:75") is None


def test_invented_and_malformed_timestamps_are_rejected():
    chunk = [llm.Line("01:05", "text")]
    accepted, rejected = llm.verify_points(
        [{"time": "1:05", "point": "real"}, {"time": "01:06", "point": "invented"},
         {"time": "soon", "point": "vague"}, {"time": "01:05", "point": " "}, "junk"],
        chunk)
    assert accepted == [{"marker": "01:05", "point": "real"}]
    assert len(rejected) == 4
    assert llm.verify_points(None, chunk) == ([], [])


def test_report_uses_source_timestamps_and_drops_invented_ones():
    client = ScriptedClient([
        {"time": "01:05", "point": "Caching prices served stale prices."},
        {"time": "1:00:00", "point": "An index fixed the discount query."},
        {"time": "59:59", "point": "Invented."}], REDUCE)
    report = analysis.analyze_llm(cues(), client, limit=5, vid="abcDEF_1234")
    assert [p["start"] for p in report["key_points"]] == ["00:01:05.000", "01:00:00.000"]
    assert report["key_points"][1]["link"].endswith("&t=3600s")
    assert report["stats"]["rejected_count"] == 1
    assert report["rejected_points"][0]["time"] == "59:59"
    # "served" is not in the source, the other three content words are.
    assert report["key_points"][0]["support"] == 0.75


def test_no_valid_timestamp_is_an_error():
    client = ScriptedClient([{"time": "09:09", "point": "x"}] * 3, REDUCE)
    with pytest.raises(llm.LLMError, match="valid timestamp"):
        analysis.analyze_llm(cues(), client)


class EchoClient(ScriptedClient):
    """Answers each map request with the first marker it was shown."""

    def __init__(self, reduce_reply):
        super().__init__([], reduce_reply)

    def chat_json(self, system, user, schema, num_predict=900):
        if "selected_ids" not in schema["properties"]:
            marker = user.split("<section>\n[")[1].split("]")[0]
            self.map_replies.append({"time": marker, "point": marker})
        return super().chat_json(system, user, schema, num_predict)


def test_each_section_gets_its_own_request_and_long_sections_are_split():
    lines = [llm.Line(f"{i // 60:02}:{i % 60:02}", "word " * 100) for i in range(40)]
    reduce = {"selected_ids": [1, 2], "summary": "All parts.", "topics": []}
    client = EchoClient(reduce)
    result = llm.summarise(lines, client, limit=8)
    assert result["chunks"] == 8 and len(client.prompts) == 9
    assert [p["point"] for p in result["key_points"]][-1] >= "00:35"
    assert all(len(prompt) < llm.CHUNK_CHARS + 600 for prompt in client.prompts[:-1])

    client = EchoClient(reduce)
    result = llm.summarise(lines, client, limit=2)
    assert result["chunks"] > 2
    assert len(result["key_points"]) == 2


@pytest.mark.parametrize("n_lines,count", [(40, 8), (8, 8), (3, 8), (9, 2), (20, 1)])
def test_sections_cover_every_line_once_in_order(n_lines, count):
    lines = [llm.Line(f"#{i}", "x" * (1 + (i % 7) * 30)) for i in range(n_lines)]
    sections = llm.split_sections(lines, count)
    assert len(sections) == min(count, n_lines) and all(sections)
    assert [line for section in sections for line in section] == lines


def test_extra_points_fall_back_to_an_even_spread_without_a_selection():
    lines = [llm.Line(f"#{i}", "word " * 500) for i in range(1, 7)]
    client = EchoClient({"selected_ids": [42], "summary": "s", "topics": []})
    result = llm.summarise(lines, client, limit=2)
    assert result["candidate_points"] > 2
    assert result["selection_fallback"] is True
    assert len(result["key_points"]) == 2
    assert result["key_points"][1]["marker"] not in ("#1", "#2")


def test_one_very_long_line_is_split():
    chunks = llm.chunk_lines([llm.Line("#1", "word " * 5000)])
    assert len(chunks) > 1
    assert sum(len(l.text.split()) for c in chunks for l in c) == 5000


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_client_request_shape_and_telemetry(events):
    sent = {}

    def fake(request, timeout):
        sent.update(json.loads(request.data), timeout=timeout)
        return Reply(json.dumps({"message": {"content": '{"ok": true}'},
                                 "prompt_eval_count": 12, "eval_count": 3}).encode())

    with patch("urllib.request.urlopen", fake):
        assert llm.OllamaClient().chat_json("sys", "SECRET TEXT", {"type": "object"}) == {"ok": True}
    assert sent["options"]["num_ctx"] == 4096 and sent["options"]["num_predict"]
    assert sent["think"] is False and sent["format"] == {"type": "object"}
    raw = events.read_text("utf-8")
    assert "SECRET TEXT" not in raw
    event = json.loads(raw)
    assert set(event) == {
        "ts", "project", "request_id", "attempt_id", "team", "provider", "model",
        "status", "error_type", "latency_ms", "input_tokens", "output_tokens",
        "token_basis", "cost_usd", "cost_basis", "failover"}
    assert (event["status"], event["input_tokens"], event["token_basis"]) == ("ok", 12, "measured")


@pytest.mark.parametrize("effect", [
    urllib.error.URLError("refused"), TimeoutError("slow")])
def test_unreachable_model_raises_and_logs_error(events, effect):
    with patch("urllib.request.urlopen", side_effect=effect):
        with pytest.raises(llm.LLMError, match="failed"):
            llm.OllamaClient().chat_json("s", "u", {})
    assert json.loads(events.read_text("utf-8"))["status"] == "error"


def test_truncated_reply_is_reported(events):
    body = json.dumps({"message": {"content": '{"a": '}, "done_reason": "length"}).encode()
    with patch("urllib.request.urlopen", return_value=Reply(body)):
        with pytest.raises(llm.LLMError, match="cut off"):
            llm.OllamaClient().chat_json("s", "u", {})


def test_cli_keeps_extracts_when_llm_is_down(capsys, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("Sensors read water. Alerts fire. Data stays local.", "utf-8")
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
        assert s.main([str(path), "--llm"]) == 2
    out = capsys.readouterr()
    assert "local LLM failed" in out.err
    assert len(json.loads(out.out)["summary"]) == 3


def test_cli_rejects_bad_video_url(capsys, tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("One. Two.", "utf-8")
    assert s.main([str(path), "--video-url", "https://example.com/x"]) == 2
    assert "YouTube" in capsys.readouterr().err


def test_invented_times_inside_generated_text_are_rejected():
    chunk = [llm.Line("01:05", "We ship at 17:30 today.")]
    accepted, rejected = llm.verify_points(
        [{"time": "01:05", "point": "Said at 1:05: shipping is at 17:30."},
         {"time": "01:05", "point": "At 59:59 the release was cancelled."}], chunk)
    assert [p["point"] for p in accepted] == ["Said at 1:05: shipping is at 17:30."]
    assert "cites a time" in rejected[0]["reason"]


def test_summary_sentences_and_topics_with_invented_times_are_dropped():
    reply = {"selected_ids": 5, "topics": ["caching", "the 12:34 outage"],
             "summary": "Two fixes shipped. At 12:34 the site crashed."}
    client = ScriptedClient([{"time": "01:05", "point": "Stale prices."}], reply)
    result = llm.summarise([llm.Line("01:05", "Stale prices.")], client, 1)
    assert result["summary"] == "Two fixes shipped."
    assert result["topics"] == ["caching"]


@pytest.mark.parametrize("summary", [None, "Everything broke at 09:09."])
def test_unusable_summary_is_an_error(summary):
    reply = {"selected_ids": [1], "summary": summary, "topics": []}
    client = ScriptedClient([{"time": "01:05", "point": "Stale prices."}], reply)
    with pytest.raises(llm.LLMError, match="no summary"):
        llm.summarise([llm.Line("01:05", "Stale prices.")], client, 1)
