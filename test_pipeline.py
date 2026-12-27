from pathlib import Path

import pytest

import analysis
import summarizer as s
import youtube

SAMPLES = Path(__file__).parent / "samples"
VID = "abcDEF_1234"


def test_pasted_transcript_on_separate_lines_and_inline():
    separate = "0:05\nhello there\nmore words\n1:02:03\ngoodbye"
    inline = "[00:05] hello there more words\n[1:02:03] goodbye"
    expected = [s.Cue("hello there more words", 5000), s.Cue("goodbye", 3723000)]
    assert s.parse_transcript(separate, "txt") == expected
    assert s.parse_transcript(inline, "txt") == expected


def test_pasted_timestamps_must_not_go_backwards():
    with pytest.raises(ValueError, match="backwards"):
        s.parse_transcript("1:00\nlater\n0:30\nearlier", "txt")


def test_ordinary_text_with_a_single_time_is_not_treated_as_timed():
    cues = s.parse_transcript("9:00 is when we start.\nBring notes.", "txt")
    assert all(c.start_ms is None for c in cues)


@pytest.mark.parametrize("raw", ["x" * (s.MAX_BYTES + 1), "abc\x00def"])
def test_oversized_and_binary_input_rejected(raw):
    with pytest.raises(ValueError):
        s.parse_transcript(raw, "txt")


def test_non_utf8_file_rejected(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_bytes(b"\xff\xfe\xfa not utf-8")
    with pytest.raises(ValueError, match="UTF-8"):
        s.load_transcript(path)


def test_merge_sentences_keeps_first_start_and_last_end():
    cues = [s.Cue("The page", 0, 1000), s.Cue("was slow.", 1000, 2000),
            s.Cue("We fixed it.", 2000, 3000)]
    assert s.merge_sentences(cues) == [s.Cue("The page was slow.", 0, 2000),
                                       s.Cue("We fixed it.", 2000, 3000)]


def test_merge_sentences_caps_unpunctuated_captions():
    cues = [s.Cue("alpha beta gamma delta", i * 1000, (i + 1) * 1000) for i in range(12)]
    merged = s.merge_sentences(cues)
    assert [c.start_ms for c in merged] == [0, 4000, 8000]
    assert all(len(c.text.split()) == 16 for c in merged)


@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={VID}&list=x",
    f"https://youtu.be/{VID}?si=abc", f"youtube.com/shorts/{VID}",
    f"https://m.youtube.com/live/{VID}", f"https://www.youtube.com/embed/{VID}"])
def test_video_id_accepts_common_url_forms(url):
    assert youtube.video_id(url) == VID


@pytest.mark.parametrize("url", [
    f"https://youtube.com.evil.example/watch?v={VID}",
    f"https://evil.example/?u=https://youtu.be/{VID}",
    f"javascript://youtube.com/watch?v={VID}", "https://www.youtube.com/watch?v=short",
    f"https://www.youtube.com/watch?v={VID}extra", "not a url"])
def test_video_id_rejects_other_urls(url):
    with pytest.raises(ValueError):
        youtube.video_id(url)


def test_links_use_whole_seconds_from_the_source():
    cues = s.load_transcript(SAMPLES / "meeting_release_planning.srt")
    report = analysis.analyze_extractive(cues, 5, VID)
    starts = {s.stamp(c.start_ms): c.start_ms for c in cues}
    assert len(report["key_points"]) == 5
    for point in report["key_points"]:
        assert point["link"] == (f"https://www.youtube.com/watch?v={VID}"
                                 f"&t={starts[point['start']] // 1000}s")
    assert 0 < report["stats"]["compression_ratio"] < 1


def test_no_links_without_a_url_or_timestamps():
    cues = s.parse_transcript("One sensor. Two sensors. Three sensors.", "txt")
    report = analysis.analyze_extractive(cues, 2, VID)
    assert report["timing"] == "unavailable"
    assert all(p["link"] is None for p in report["key_points"])


def test_topics_report_first_mention():
    cues = s.load_transcript(SAMPLES / "talk_checkout_performance.vtt")
    topics = analysis.extract_topics(s.merge_sentences(cues))
    assert len(topics) == 6
    names = " ".join(t["topic"] for t in topics)
    assert "cache" in names or "database" in names
    assert all(t["mentions"] >= 2 and t["first_mention"] for t in topics)
